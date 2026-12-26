"""Space: who owns which part of the pitch, for how long, and how quickly it closes.

"Area-time" is simply: this player owned this much ground for this many seconds. A
midfielder who is always in space is worth more than one who is always in a crowd, and
without tracking data nobody can put a number on that without watching the whole match.

Ownership is settled by who gets there first, not by who is nearest: a player running at
speed reaches ground ahead of them sooner than a standing player two metres closer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pitch_zones import Pitch, third


@dataclass(frozen=True)
class SpaceConfig:
    grid_m: float = 2.0         # how finely the pitch is cut up; 2 m is about 1800 squares
    top_speed_mps: float = 7.0  # how fast a player can cover ground
    reaction_s: float = 0.0     # how far their current run carries them before they can turn


def grid_points(pitch: Pitch = Pitch(), config: SpaceConfig = SpaceConfig()) -> np.ndarray:
    xs = np.arange(-pitch.half_length + config.grid_m / 2, pitch.half_length, config.grid_m)
    ys = np.arange(-pitch.half_width + config.grid_m / 2, pitch.half_width, config.grid_m)
    mesh = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    return mesh.reshape(-1, 2)


def time_to_reach(players: list[dict], targets: np.ndarray, config: SpaceConfig = SpaceConfig()) -> np.ndarray:
    """Seconds for each player to reach each square. Shape: (players, squares).

    A player already moving keeps their speed for a moment, so the ground in front of them is
    closer in time than the ground behind. That drifting time is part of the answer and is
    added back on: without it a player sprinting at a target two metres away "arrives" almost
    instantly, which is how a model ends up claiming nobody can ever be pressed.

    With `reaction_s` at zero this is plain distance over top speed, and every player is
    shifted by the same amount when it is not, so it never changes who gets somewhere first.
    """
    spots = np.array([[p["pitch_x"], p["pitch_y"]] for p in players], dtype=float)
    speeds = np.array([[p.get("vx", 0.0), p.get("vy", 0.0)] for p in players], dtype=float)
    lead = speeds * config.reaction_s
    offset = targets[None, :, :] - (spots + lead)[:, None, :]
    return config.reaction_s + np.linalg.norm(offset, axis=2) / config.top_speed_mps


def control_areas(
    players: list[dict],
    pitch: Pitch = Pitch(),
    config: SpaceConfig = SpaceConfig(),
) -> dict[int, float]:
    """Square metres each player would reach first."""
    if not players:
        return {}
    targets = grid_points(pitch, config)
    times = time_to_reach(players, targets, config)
    owner = np.argmin(times, axis=0)
    cell = config.grid_m ** 2
    counts = np.bincount(owner, minlength=len(players))
    return {int(players[index]["player_id"]): float(counts[index] * cell) for index in range(len(players))}


def team_control(players: list[dict], pitch: Pitch = Pitch(), config: SpaceConfig = SpaceConfig()) -> dict[str, float]:
    """Square metres each side would reach first."""
    areas = control_areas(players, pitch, config)
    out: dict[str, float] = {}
    for player in players:
        team = str(player.get("team"))
        out[team] = out.get(team, 0.0) + areas.get(int(player["player_id"]), 0.0)
    return out


def area_time(
    frames: list[list[dict]],
    times_s: list[float],
    pitch: Pitch = Pitch(),
    config: SpaceConfig = SpaceConfig(),
) -> dict[int, float]:
    """Area-time: square metres owned, added up over the seconds they were owned.

    The unit is m2 x s. On its own the number is large and meaningless; compared between
    players over the same stretch of match it is exactly the thing a scout wants.
    """
    totals: dict[int, float] = {}
    for index, players in enumerate(frames):
        if index + 1 < len(times_s):
            step = times_s[index + 1] - times_s[index]
        else:
            step = times_s[index] - times_s[index - 1] if index else 0.0
        for player_id, area in control_areas(players, pitch, config).items():
            totals[player_id] = totals.get(player_id, 0.0) + area * step
    return totals


def time_to_pressure(
    player: dict,
    opponents: list[dict],
    config: SpaceConfig = SpaceConfig(),
) -> float:
    """How long the nearest opponent needs to reach this player. Small means hurried."""
    if not opponents:
        return float("inf")
    spot = np.array([[player["pitch_x"], player["pitch_y"]]], dtype=float)
    return float(np.min(time_to_reach(opponents, spot, config)))


def pressure_on_everyone(players: list[dict], config: SpaceConfig = SpaceConfig()) -> dict[int, float]:
    out: dict[int, float] = {}
    for player in players:
        others = [p for p in players if p.get("team") != player.get("team")]
        out[int(player["player_id"])] = time_to_pressure(player, others, config)
    return out


def space_created(
    players: list[dict],
    player_id: int,
    pitch: Pitch = Pitch(),
    config: SpaceConfig = SpaceConfig(),
) -> float:
    """How much ground this player denies the opposition simply by standing there.

    Take him out of the picture and his opponents own more of the pitch. That difference is
    what his position is worth, and it is never negative: a player can only take ground away
    from the other team, never hand it to them.
    """
    mine = next((p for p in players if int(p["player_id"]) == player_id), None)
    if mine is None:
        return 0.0
    team = str(mine.get("team"))
    rest = [p for p in players if int(p["player_id"]) != player_id]
    before = {k: v for k, v in team_control(players, pitch, config).items() if k != team}
    after = {k: v for k, v in team_control(rest, pitch, config).items() if k != team}
    return float(sum(after.values()) - sum(before.values()))


# --- runs off the ball ----------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    start_index: int
    end_index: int
    distance_m: float
    top_speed_mps: float
    kind: str  # "forward", "sideways" or "recovery"


def find_runs(
    times_s,
    path,
    min_speed_mps: float = 5.0,
    min_seconds: float = 0.8,
    attacking_right: bool = True,
) -> list[Run]:
    """Stretches where a player really runs, and which way.

    Walking about is not a run. A run is a burst held for the best part of a second, which
    is what separates a striker attacking the space behind from one drifting into it.
    """
    times_s = np.asarray(times_s, dtype=float)
    path = np.asarray(path, dtype=float).reshape(-1, 2)
    if len(path) < 3:
        return []
    steps = np.diff(times_s)
    steps[steps <= 0] = np.nan
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1) / steps
    fast = speed >= min_speed_mps
    runs: list[Run] = []
    start = None
    for index in range(len(fast) + 1):
        running = bool(fast[index]) if index < len(fast) else False
        if running and start is None:
            start = index
        elif not running and start is not None:
            if times_s[index] - times_s[start] >= min_seconds:
                piece = path[start: index + 1]
                shift = piece[-1] - piece[0]
                along = shift[0] if attacking_right else -shift[0]
                if abs(along) < abs(shift[1]):
                    kind = "sideways"
                else:
                    kind = "forward" if along > 0 else "recovery"
                runs.append(Run(
                    start_index=start, end_index=index,
                    distance_m=float(np.sum(np.linalg.norm(np.diff(piece, axis=0), axis=1))),
                    top_speed_mps=float(np.nanmax(speed[start:index])),
                    kind=kind,
                ))
            start = None
    return runs


def area_time_by_zone(
    frames: list[list[dict]],
    times_s: list[float],
    attacking_right: dict[str, bool] | None = None,
    pitch: Pitch = Pitch(),
    config: SpaceConfig = SpaceConfig(),
) -> dict[int, dict[str, float]]:
    """Area-time split by which third of the pitch the ground is in.

    The whole-pitch total hides the thing worth knowing. A centre-back owns enormous space in
    front of his own goal because nobody contests it; a number ten who owns 40 m2 in the
    final third is doing something far harder. Splitting the total by third is what turns
    area-time from a curiosity into a recruitment number.

    Returns player_id -> {"defensive": m2*s, "middle": ..., "attacking": ...}, each third
    measured from that player's own attacking direction.
    """
    attacking_right = attacking_right or {}
    targets = grid_points(pitch, config)
    cell = config.grid_m ** 2
    totals: dict[int, dict[str, float]] = {}

    for index, players in enumerate(frames):
        if not players:
            continue
        if index + 1 < len(times_s):
            step = times_s[index + 1] - times_s[index]
        else:
            step = times_s[index] - times_s[index - 1] if index else 0.0
        if step <= 0:
            continue
        owner = np.argmin(time_to_reach(players, targets, config), axis=0)
        for position, player in enumerate(players):
            mine = owner == position
            if not mine.any():
                continue
            player_id = int(player["player_id"])
            right = attacking_right.get(str(player.get("team")), True)
            names = third(targets[mine], attacking_right=right, pitch=pitch)
            row = totals.setdefault(player_id, {"defensive": 0.0, "middle": 0.0, "attacking": 0.0})
            for name in names:
                row[name] += cell * step
    return totals
