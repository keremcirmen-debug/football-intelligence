"""Who played the ball: decided from before and after the touch, not from one instant.

Looking at the single frame of an event and taking the nearest player gets the named actor
right about two times in three, even on ground-truth positions. Three things carry the
rest of the information:

  * the strike — the ball changes velocity when somebody plays it, and that moment is
    sharper than any event clock;
  * the line — after a pass the ball runs in a straight line, so the passer sits on that
    line behind the ball, not merely near it;
  * what happens next — the player who ends up with the ball says whether it was a pass to
    a team-mate or a ball lost.

A loose ball, with nobody close enough, belongs to nobody: the rule answers `None` rather
than naming the closest body on the pitch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TouchConfig:
    smooth_frames: int = 3          # ball positions wobble; a short average steadies the direction
    max_reach_m: float = 3.0        # further than this, the player cannot have played the ball
    margin_m: float = 0.0           # how much closer the winner must be than the runner-up
    ray_weight: float = 0.5         # how much the "behind the line" distance counts next to plain distance
    receiver_radius_m: float = 2.0
    min_pass_speed_mps: float = 6.0  # a struck ball outruns a running player


def smooth_positions(positions: np.ndarray, window: int) -> np.ndarray:
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    if window <= 1 or len(positions) < window:
        return positions
    half = window // 2
    return np.stack([positions[max(0, i - half): i + half + 1].mean(axis=0) for i in range(len(positions))])


def velocities(times_s: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Metres per second between consecutive samples, repeated so it lines up with the input."""
    times_s = np.asarray(times_s, dtype=float)
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    if len(positions) < 2:
        return np.zeros_like(positions)
    steps = np.diff(times_s)
    steps[steps <= 0] = np.nan
    speed = np.diff(positions, axis=0) / steps[:, None]
    return np.vstack([speed[:1], speed])


def find_strike(times_s: np.ndarray, positions: np.ndarray, config: TouchConfig = TouchConfig()) -> int:
    """Index of the sample where the ball's velocity changes most: somebody played it."""
    positions = smooth_positions(positions, config.smooth_frames)
    speed = velocities(times_s, positions)
    change = np.linalg.norm(np.diff(speed, axis=0), axis=1)
    if not len(change) or not np.isfinite(change).any():
        return len(positions) // 2
    return int(np.nanargmax(change)) + 1


def ray_distance(player_xy: np.ndarray, ball_xy: np.ndarray, direction: np.ndarray) -> float:
    """How far a player sits off the line the ball came along, if they are behind the ball.

    A pass leaves a straight trace: the passer is on that trace, behind the ball. A player
    standing the same distance away but off to the side did not play it.
    """
    direction = np.asarray(direction, dtype=float)
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return float("inf")
    unit = direction / length
    offset = np.asarray(player_xy, dtype=float) - np.asarray(ball_xy, dtype=float)
    along = float(offset @ unit)
    if along > 0:  # in front of the ball: the ball is travelling away from them
        return float("inf")
    return float(np.linalg.norm(offset - along * unit))


def attribute_actor(
    players: list[dict],
    ball_xy: np.ndarray,
    ball_direction: np.ndarray | None,
    config: TouchConfig = TouchConfig(),
) -> tuple[int | None, str]:
    """Return (player_id, reason). `None` means the ball was nobody's."""
    if not players:
        return None, "no_players"
    ball_xy = np.asarray(ball_xy, dtype=float)
    scored = []
    for player in players:
        spot = np.array([player["pitch_x"], player["pitch_y"]], dtype=float)
        distance = float(np.linalg.norm(spot - ball_xy))
        if distance > config.max_reach_m:
            continue
        penalty = 0.0
        if ball_direction is not None and config.ray_weight:
            off_line = ray_distance(spot, ball_xy, ball_direction)
            penalty = config.ray_weight * min(off_line, config.max_reach_m * 2)
        scored.append((distance + penalty, distance, player))
    if not scored:
        return None, "loose_ball"
    scored.sort(key=lambda item: item[0])
    if len(scored) > 1 and scored[1][0] - scored[0][0] < config.margin_m:
        return None, "contested"
    return int(scored[0][2]["player_id"]), "touch"


def find_receiver(
    frames: list[int],
    ball_positions: np.ndarray,
    players_by_frame: dict[int, list[dict]],
    start_index: int,
    actor: int | None,
    config: TouchConfig = TouchConfig(),
) -> tuple[int | None, int | None]:
    """First player other than the actor to come within reach of the ball. (player_id, frame)"""
    ball_positions = np.asarray(ball_positions, dtype=float).reshape(-1, 2)
    for index in range(start_index + 1, len(frames)):
        frame = frames[index]
        crowd = players_by_frame.get(frame) or []
        ball = ball_positions[index]
        for player in sorted(
            crowd, key=lambda p: float(np.linalg.norm(np.array([p["pitch_x"], p["pitch_y"]]) - ball))
        ):
            spot = np.array([player["pitch_x"], player["pitch_y"]], dtype=float)
            if float(np.linalg.norm(spot - ball)) > config.receiver_radius_m:
                break
            if actor is None or int(player["player_id"]) != actor:
                return int(player["player_id"]), frame
    return None, None


@dataclass(frozen=True)
class SegmentConfig:
    reach_m: float = 3.0
    smooth_frames: int = 5     # majority filter: removes one-frame flickers between two close players
    min_hold_frames: int = 3   # a spell shorter than this is not somebody having the ball


def nearest_holder(players: list[dict], ball_xy: np.ndarray, reach_m: float) -> int | None:
    best, best_distance = None, reach_m
    for player in players:
        spot = np.array([player["pitch_x"], player["pitch_y"]], dtype=float)
        distance = float(np.linalg.norm(spot - np.asarray(ball_xy, dtype=float)))
        if distance <= best_distance:
            best, best_distance = int(player["player_id"]), distance
    return best


def majority_filter(holders: list[int | None], window: int) -> list[int | None]:
    """Each frame takes the most common holder of its neighbourhood, looking both ways."""
    from collections import Counter

    if window <= 1 or len(holders) < window:
        return list(holders)
    half = window // 2
    out: list[int | None] = []
    for index in range(len(holders)):
        piece = [h for h in holders[max(0, index - half): index + half + 1] if h is not None]
        out.append(Counter(piece).most_common(1)[0][0] if piece else None)
    return out


def possession_segments(
    frames: list[int],
    holders: list[int | None],
    config: SegmentConfig = SegmentConfig(),
) -> list[tuple[int, int, int | None]]:
    """Group frames into spells of (start frame, end frame, holder).

    Having the ball lasts; it is not an instant. Spells shorter than `min_hold_frames` are
    dropped to nobody, so a defender the ball merely passes by does not get credited.
    """
    smoothed = majority_filter(holders, config.smooth_frames)
    segments: list[tuple[int, int, int | None]] = []
    start = 0
    for index in range(1, len(smoothed) + 1):
        if index == len(smoothed) or smoothed[index] != smoothed[start]:
            holder = smoothed[start]
            if holder is not None and index - start < config.min_hold_frames:
                holder = None
            segments.append((frames[start], frames[index - 1], holder))
            start = index
    return segments


def holder_at(segments: list[tuple[int, int, int | None]], frame: int) -> int | None:
    """Who had the ball at this frame, or in the spell that ended most recently before it."""
    last: int | None = None
    for start, end, holder in segments:
        if start <= frame <= end:
            return holder if holder is not None else last
        if end < frame and holder is not None:
            last = holder
    return last


@dataclass(frozen=True)
class ControlConfig:
    """Radii from the tracking-data event-detection literature (arXiv 2202.00804).

    A player is only in possession when the ball is at their feet: half a metre to a metre,
    not the two to three metres a naive rule uses. A wider circle swallows a whole crowd
    and the rule then has to guess.
    """
    possession_radius_m: float = 1.0
    duel_radius_m: float = 1.0


def ball_control_state(
    players: list[dict],
    ball_xy: np.ndarray,
    config: ControlConfig = ControlConfig(),
) -> tuple[str, int | None]:
    """Who, if anyone, controls the ball. Returns (state, player_id).

    States: `possession` (one player, ball at their feet), `duel` (two opponents contest it),
    `loose` (nobody close enough). A duel beats possession: when two opponents are on the
    ball, it belongs to neither of them yet.
    """
    ball_xy = np.asarray(ball_xy, dtype=float)
    distances = [
        (float(np.linalg.norm(np.array([p["pitch_x"], p["pitch_y"]], dtype=float) - ball_xy)), p)
        for p in players
    ]
    in_duel_zone = [p for d, p in distances if d <= config.duel_radius_m]
    if len({p.get("team") for p in in_duel_zone}) > 1:
        return "duel", None
    in_possession = [(d, p) for d, p in distances if d <= config.possession_radius_m]
    if not in_possession:
        return "loose", None
    nearest = min(in_possession, key=lambda item: item[0])[1]
    return "possession", int(nearest["player_id"])


def control_series(
    frames: list[int],
    ball_positions: np.ndarray,
    players_by_frame: dict[int, list[dict]],
    config: ControlConfig = ControlConfig(),
) -> list[tuple[str, int | None]]:
    ball_positions = np.asarray(ball_positions, dtype=float).reshape(-1, 2)
    return [
        ball_control_state(players_by_frame.get(frame) or [], ball_positions[index], config)
        for index, frame in enumerate(frames)
    ]


def last_controller(states: list[tuple[str, int | None]], index: int, look_back: int) -> int | None:
    """The most recent player to control the ball at or before `index`.

    While the ball is in flight nobody controls it, but the pass still belongs to whoever
    struck it. Walking backwards from the event finds that player.
    """
    for step in range(index, max(-1, index - look_back - 1), -1):
        state, player = states[step]
        if state == "possession" and player is not None:
            return player
    return None


def find_launch(times_s: np.ndarray, positions: np.ndarray, min_jump_mps: float = 3.0) -> int | None:
    """Index of the frame where the ball is struck, or None if it never speeds up.

    A struck ball jumps in speed: a player running with it covers about 7 m/s, a pass leaves
    at three times that. The frame before the jump is the touch. This needs real positions —
    on data rounded to a metre grid the jump is buried in rounding noise.
    """
    speeds = np.linalg.norm(velocities(np.asarray(times_s, dtype=float), positions), axis=1)
    if len(speeds) < 3:
        return None
    jumps = np.diff(speeds)
    index = int(np.nanargmax(jumps))
    return index if jumps[index] >= min_jump_mps else None


def on_the_ground(ball_height_m: float | None, max_height_m: float = 0.5) -> bool:
    """A ball above head height is nobody's, whatever the map says about distances."""
    return ball_height_m is None or ball_height_m <= max_height_m


# --- what became of the ball after the touch -------------------------------------------

@dataclass(frozen=True)
class OutcomeConfig:
    """Settings for reading what happened after a touch.

    The ball belongs to nobody for long stretches, so the question "who ended up with it"
    is answered by walking forward until somebody is close enough for long enough, not by
    taking the nearest body in the next frame.
    """
    reach_m: float = 1.5            # close enough to have taken the ball
    hold_frames: int = 2            # and close for this many frames running, so a ball passing by does not count
    max_frames: int = 150           # about five seconds at 30 fps; after that the pass is somebody else's story
    max_height_m: float = 1.0       # a ball flying over a player's head is not theirs
    half_length_m: float = 52.5
    half_width_m: float = 34.0
    margin_m: float = 0.5           # how far past the line the ball has to be to call it out
    nearest_only: int = 1           # how many of the closest players in a frame may claim the ball
    depart_m: float = 3.0           # nobody receives the ball until it has left the toucher's feet
    claim_speed_mps: float = 12.0   # a ball still flying past is not under anybody's control
    fps: float = 29.97


OUT_OF_PLAY = "out_of_play"
COMPLETED = "completed"
TURNOVER = "turnover"
KEPT = "kept"
UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class Outcome:
    kind: str
    receiver_id: int | None = None
    frame: int | None = None
    team: str | None = None


def off_the_pitch(ball_xy: np.ndarray, config: OutcomeConfig = OutcomeConfig()) -> bool:
    x, y = float(ball_xy[0]), float(ball_xy[1])
    return (
        abs(x) > config.half_length_m + config.margin_m
        or abs(y) > config.half_width_m + config.margin_m
    )


def _within(players: list[dict], ball_xy: np.ndarray, reach_m: float) -> list[tuple[float, dict]]:
    ball_xy = np.asarray(ball_xy, dtype=float)
    near = [
        (float(np.linalg.norm(np.array([p["pitch_x"], p["pitch_y"]], dtype=float) - ball_xy)), p)
        for p in players
    ]
    return sorted([item for item in near if item[0] <= reach_m], key=lambda item: item[0])


def resolve_with_outcome(
    frames: list[int],
    ball_positions: np.ndarray,
    players_by_frame: dict[int, list[dict]],
    start_index: int,
    actor: int | None,
    actor_team: str | None = None,
    config: OutcomeConfig = OutcomeConfig(),
    ball_heights: list[float | None] | None = None,
) -> Outcome:
    """What became of the ball after the touch at `start_index`.

    Walks forward frame by frame. The first player other than the toucher who stays within
    reach for `hold_frames` running frames is the one who came out with it; same team means
    the pass found its man, the other team means the ball was lost. If the ball crosses a
    line first, nobody received it. If only the toucher is ever near it, they kept it.
    """
    ball_positions = np.asarray(ball_positions, dtype=float).reshape(-1, 2)
    streaks: dict[int, int] = {}
    teams: dict[int, str | None] = {}
    actor_seen = False
    struck_at = ball_positions[start_index]
    gone = config.depart_m <= 0
    last = min(len(frames), start_index + 1 + config.max_frames)
    for index in range(start_index + 1, last):
        ball = ball_positions[index]
        if off_the_pitch(ball, config):
            return Outcome(OUT_OF_PLAY, None, frames[index], None)
        if ball_heights is not None and not on_the_ground(ball_heights[index], config.max_height_m):
            continue  # in flight over everybody: nobody has taken it yet
        if not gone and float(np.linalg.norm(ball - struck_at)) >= config.depart_m:
            gone = True
        if not gone:
            continue  # still at the toucher's feet; whoever is pressing him has not taken it
        if config.claim_speed_mps:
            step = float(np.linalg.norm(ball - ball_positions[index - 1])) * config.fps
            if step > config.claim_speed_mps:
                continue  # whistling past: near, but not taken
        near = _within(players_by_frame.get(frames[index]) or [], ball, config.reach_m)
        present = set()
        for _, player in near[: config.nearest_only]:
            player_id = int(player["player_id"])
            present.add(player_id)
            teams[player_id] = player.get("team")
            if actor is not None and player_id == actor:
                actor_seen = True
                continue
            streaks[player_id] = streaks.get(player_id, 0) + 1
            if streaks[player_id] >= config.hold_frames:
                team = teams.get(player_id)
                if actor_team is None or team is None or team == actor_team:
                    kind = COMPLETED
                else:
                    kind = TURNOVER
                return Outcome(kind, player_id, frames[index], team)
        for player_id in list(streaks):
            if player_id not in present:
                streaks[player_id] = 0
    if actor is not None and actor_seen:
        return Outcome(KEPT, actor, None, actor_team)
    return Outcome(UNRESOLVED, None, None, None)


def _tie_scores(
    ids: list[int],
    frames: list[int],
    ball_positions: np.ndarray,
    players_by_frame: dict[int, list[dict]],
    start_index: int,
    config: OutcomeConfig,
    step: int,
) -> dict[int, int]:
    """How many frames each candidate is alone on the ball, walking one way from the touch."""
    scores = {player_id: 0 for player_id in ids}
    span = config.max_frames
    index = start_index + step
    while 0 <= index < len(frames) and abs(index - start_index) <= span:
        near = _within(players_by_frame.get(frames[index]) or [], ball_positions[index], config.reach_m)
        holders = [int(p["player_id"]) for _, p in near if int(p["player_id"]) in scores]
        if len(holders) == 1:
            scores[holders[0]] += 1
        index += step
    return scores


def _pick(scores: dict[int, int]) -> int | None:
    best = max(scores.values())
    if best == 0:
        return None
    winners = [player_id for player_id, value in scores.items() if value == best]
    return winners[0] if len(winners) == 1 else None


def break_tie_with_future(
    candidates: list[dict],
    frames: list[int],
    ball_positions: np.ndarray,
    players_by_frame: dict[int, list[dict]],
    start_index: int,
    config: OutcomeConfig = OutcomeConfig(),
) -> int | None:
    """Two players equally close to the ball: whoever is alone on it soon after took it.

    This answers "who ended up with it", which is the receiver's question. It is the wrong
    way round for "who played it": the passer is the one who gives the ball away, so looking
    forward names his opponent.
    """
    ids = [int(p["player_id"]) for p in candidates]
    if len(ids) < 2:
        return ids[0] if ids else None
    ball_positions = np.asarray(ball_positions, dtype=float).reshape(-1, 2)
    return _pick(_tie_scores(ids, frames, ball_positions, players_by_frame, start_index, config, 1))


def break_tie_with_past(
    candidates: list[dict],
    frames: list[int],
    ball_positions: np.ndarray,
    players_by_frame: dict[int, list[dict]],
    start_index: int,
    config: OutcomeConfig = OutcomeConfig(),
) -> int | None:
    """Two players equally close to the ball: whoever was alone on it just before played it."""
    ids = [int(p["player_id"]) for p in candidates]
    if len(ids) < 2:
        return ids[0] if ids else None
    ball_positions = np.asarray(ball_positions, dtype=float).reshape(-1, 2)
    return _pick(_tie_scores(ids, frames, ball_positions, players_by_frame, start_index, config, -1))
