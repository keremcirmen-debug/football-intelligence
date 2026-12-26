"""Finding the ball without seeing it — the hand-written attempt.

Twenty-two players are a very good ball sensor. Defenders close on whoever has it, the back
line rises and falls with it, the whole shape leans towards it. So the ball's position is
written in the positions of the players, and this module tries to read it back out with
rules a person can state in a sentence.

Why bother, when tracking data comes with a ball? Because a video pipeline does not: the
ball is a few pixels of white on a wide shot and it is lost on every long pass. Players are
found reliably. If the ball can be inferred from them, the hardest part of the video problem
stops mattering.

The honest result is in `docs/results.md`: these rules get to about 16 m of the ball and no
further, which is why `ball_features.py` hands the same signals to a model instead. The
module is kept because the comparison is the finding.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BallGuessConfig:
    pressure_range_m: float = 12.0   # how far away an opponent still counts as closing in
    closing_weight: float = 1.0      # how much an opponent running at you counts
    crowd_weight: float = 0.6        # how much simply being surrounded counts
    lean_weight: float = 0.4         # how much the team's lean towards a player counts
    switch_cost: float = 0.35        # price of saying the ball changed hands, per metre
    max_switch_m: float = 40.0       # further than this in one frame is impossible
    carry_lead_m: float = 0.6        # the ball sits this far in front of the player's feet


def _positions(players: list[dict]) -> np.ndarray:
    return np.array([[p["pitch_x"], p["pitch_y"]] for p in players], dtype=float)


def _velocities(players: list[dict]) -> np.ndarray:
    return np.array([[p.get("vx", 0.0), p.get("vy", 0.0)] for p in players], dtype=float)


def holder_scores(players: list[dict], config: BallGuessConfig = BallGuessConfig()) -> np.ndarray:
    """A score per player: how much the other twenty-one behave as if he has the ball.

    Three things are added up:

      * opponents nearby — the ball draws defenders;
      * opponents running *at* him rather than merely standing near — closing speed;
      * the rest of the pitch leaning his way.
    """
    if not players:
        return np.array([])
    spots = _positions(players)
    speeds = _velocities(players)
    teams = np.array([str(p.get("team")) for p in players])
    count = len(players)

    offset = spots[None, :, :] - spots[:, None, :]      # from i to j
    distance = np.linalg.norm(offset, axis=2)
    np.fill_diagonal(distance, np.inf)
    near = np.exp(-distance / config.pressure_range_m)

    towards = np.zeros((count, count))
    lengths = np.linalg.norm(offset, axis=2)
    safe = np.where(lengths > 1e-6, lengths, 1.0)
    unit = offset / safe[:, :, None]
    for j in range(count):
        # how fast player j is closing on each player i
        towards[:, j] = np.einsum("ij,j->i", -unit[:, j, :], speeds[j])
    towards = np.clip(towards, 0.0, None)

    opponent = teams[None, :] != teams[:, None]
    crowd = (near * opponent).sum(axis=1)
    closing = (near * towards * opponent).sum(axis=1)
    lean = near.sum(axis=1)

    def scale(values: np.ndarray) -> np.ndarray:
        spread = values.max() - values.min()
        return (values - values.min()) / spread if spread > 1e-9 else np.zeros_like(values)

    return (
        config.crowd_weight * scale(crowd)
        + config.closing_weight * scale(closing)
        + config.lean_weight * scale(lean)
    )


def best_holder(players: list[dict], config: BallGuessConfig = BallGuessConfig()) -> int | None:
    scores = holder_scores(players, config)
    if not len(scores):
        return None
    return int(players[int(np.argmax(scores))]["player_id"])


def holder_sequence(
    frames: list[list[dict]],
    config: BallGuessConfig = BallGuessConfig(),
) -> list[int | None]:
    """Who has the ball in every frame, solved as one problem rather than frame by frame.

    A frame-by-frame answer flickers between two players standing together. Charging for
    every change of hands — and forbidding changes that would need the ball to cross the
    pitch instantly — turns the flicker into spells, which is what possession actually is.
    """
    if not frames:
        return []
    ids = [[int(p["player_id"]) for p in crowd] for crowd in frames]
    scores = [holder_scores(crowd, config) for crowd in frames]
    spots = [_positions(crowd) for crowd in frames]

    best = [np.array(scores[0], dtype=float)]
    trail: list[np.ndarray] = []
    for index in range(1, len(frames)):
        previous, current = spots[index - 1], spots[index]
        if not len(previous) or not len(current):
            best.append(np.array(scores[index], dtype=float))
            trail.append(np.zeros(len(current), dtype=int))
            continue
        step = np.linalg.norm(current[None, :, :] - previous[:, None, :], axis=2)
        cost = config.switch_cost * step
        same = np.array(ids[index - 1])[:, None] == np.array(ids[index])[None, :]
        cost[same] = 0.0
        cost[step > config.max_switch_m] = 1e6
        total = best[-1][:, None] - cost
        choice = np.argmax(total, axis=0)
        trail.append(choice)
        best.append(total[choice, np.arange(total.shape[1])] + scores[index])

    out: list[int | None] = [None] * len(frames)
    if not len(best[-1]):
        return out
    here = int(np.argmax(best[-1]))
    for index in range(len(frames) - 1, -1, -1):
        out[index] = ids[index][here] if ids[index] else None
        if index:
            here = int(trail[index - 1][here])
    return out


def ball_position(players: list[dict], holder_id: int | None,
                  config: BallGuessConfig = BallGuessConfig()) -> np.ndarray | None:
    """Where the ball probably is: just in front of whoever has it."""
    if holder_id is None:
        return None
    for player in players:
        if int(player["player_id"]) == holder_id:
            spot = np.array([player["pitch_x"], player["pitch_y"]], dtype=float)
            speed = np.array([player.get("vx", 0.0), player.get("vy", 0.0)], dtype=float)
            length = float(np.linalg.norm(speed))
            if length < 1e-6:
                return spot
            return spot + speed / length * config.carry_lead_m
    return None


def ball_path(frames: list[list[dict]], config: BallGuessConfig = BallGuessConfig()) -> np.ndarray:
    """A guessed ball position for every frame, smoothed so it travels instead of jumping."""
    holders = holder_sequence(frames, config)
    raw = []
    for crowd, holder in zip(frames, holders):
        spot = ball_position(crowd, holder, config)
        raw.append(spot if spot is not None else (raw[-1] if raw else np.zeros(2)))
    path = np.array(raw, dtype=float)
    if len(path) < 3:
        return path
    window = 5
    padded = np.vstack([path[:1]] * (window // 2) + [path] + [path[-1:]] * (window // 2))
    return np.stack([padded[i: i + window].mean(axis=0) for i in range(len(path))])


def meeting_point(players: list[dict], min_speed_mps: float = 1.5) -> np.ndarray | None:
    """Where the players' paths point: the spot that best sits on everybody's line of travel.

    Tried and rejected — it lands about 19 m from the ball, no better than taking the middle
    of all twenty-two players. Kept so the comparison in `docs/results.md` can be rerun.
    """
    spots = _positions(players)
    speeds = _velocities(players)
    length = np.linalg.norm(speeds, axis=1)
    keep = length >= min_speed_mps
    if keep.sum() < 3:
        return None
    unit = speeds[keep] / length[keep][:, None]
    weight = length[keep]
    matrix = np.zeros((2, 2))
    vector = np.zeros(2)
    for point, direction, w in zip(spots[keep], unit, weight):
        projector = np.eye(2) - np.outer(direction, direction)
        matrix += w * projector
        vector += w * projector @ point
    try:
        return np.linalg.solve(matrix, vector)
    except np.linalg.LinAlgError:
        return None
