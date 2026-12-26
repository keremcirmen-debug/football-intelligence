"""What each player looks like, to a model that has never seen the ball.

Hand-written rules got to about fifteen metres of the ball and no further: the signals are
there, but the weights between them are not something a person can guess. So the same
signals are handed to a model instead, one row per player per frame, and the model is asked
a single question — is this the player with the ball?

Nothing here touches the ball. The ball is only used afterwards, to mark the answers.
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = (
    "nearest_opponent_m",
    "three_nearest_opponents_m",
    "nearest_team_mate_m",
    "opponents_within_5m",
    "closing_speed",
    "opponent_crowding",
    "own_speed_mps",
    "to_own_centre_m",
    "to_opponent_centre_m",
    "to_everyone_centre_m",
    "along_pitch_m",
    "across_pitch_m",
    "nearest_opponent_rank",
    "closing_rank",
)


def frame_features(players: list[dict]) -> np.ndarray:
    """One row per player, in the order they are given. Shape: (players, features)."""
    count = len(players)
    if not count:
        return np.zeros((0, len(FEATURE_NAMES)))
    spots = np.array([[p["pitch_x"], p["pitch_y"]] for p in players], dtype=float)
    speeds = np.array([[p.get("vx", 0.0), p.get("vy", 0.0)] for p in players], dtype=float)
    teams = np.array([str(p.get("team")) for p in players])

    offset = spots[None, :, :] - spots[:, None, :]
    distance = np.linalg.norm(offset, axis=2)
    np.fill_diagonal(distance, np.inf)
    opponent = teams[None, :] != teams[:, None]
    mate = (~opponent) & np.isfinite(distance)

    opponent_distance = np.where(opponent, distance, np.inf)
    nearest_opponent = opponent_distance.min(axis=1)
    three_nearest = np.sort(opponent_distance, axis=1)[:, :3]
    three_nearest = np.where(np.isfinite(three_nearest), three_nearest, 50.0).mean(axis=1)
    nearest_mate = np.where(mate, distance, np.inf).min(axis=1)
    close_count = (opponent_distance <= 5.0).sum(axis=1)

    near = np.exp(-distance / 10.0)
    np.fill_diagonal(near, 0.0)
    safe = np.where(distance > 1e-6, distance, 1.0)
    unit = offset / safe[:, :, None]
    closing = np.zeros(count)
    for j in range(count):
        closing += np.clip(-unit[:, j, :] @ speeds[j], 0, None) * near[:, j] * opponent[:, j]
    crowding = (near * opponent).sum(axis=1)

    own_speed = np.linalg.norm(speeds, axis=1)
    everyone = spots.mean(axis=0)
    own_centre = np.array([
        spots[teams == team].mean(axis=0) if np.any(teams == team) else everyone for team in teams
    ])
    other_centre = np.array([
        spots[teams != team].mean(axis=0) if np.any(teams != team) else everyone for team in teams
    ])

    def rank(values: np.ndarray) -> np.ndarray:
        order = np.argsort(np.argsort(values))
        return order / max(1, count - 1)

    return np.column_stack([
        np.minimum(nearest_opponent, 50.0),
        three_nearest,
        np.minimum(nearest_mate, 50.0),
        close_count,
        closing,
        crowding,
        own_speed,
        np.linalg.norm(spots - own_centre, axis=1),
        np.linalg.norm(spots - other_centre, axis=1),
        np.linalg.norm(spots - everyone, axis=1),
        spots[:, 0],
        np.abs(spots[:, 1]),
        rank(nearest_opponent),
        rank(-closing),
    ])
