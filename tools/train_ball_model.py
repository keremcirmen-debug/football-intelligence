"""Train the "which of these twenty-two has the ball" model.

One row per player per frame, built only from where the players are and how they are moving.
The ball is used once, to mark the rows: the player nearest the ball at that frame is the
answer. At prediction time the ball is never seen.

    python tools/train_ball_model.py --data data/pff --games 10503 10504 --out models/ball_holder.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier

from football_intelligence.ball_features import FEATURE_NAMES, frame_features
from pff_data import add_speeds, ball_of, load_roster, players_of, read_frames

NEAR_M = 2.0  # how close the nearest player must be for the frame to be worth learning from


def read_match(game_dir: Path, game: str, step: int = 3):
    """Every `step`-th frame of a match: positions with speeds, and the ball."""
    roster = load_roster(game_dir / "rosters" / f"{game}.json")
    crowds, balls = [], []
    for index, frame in enumerate(read_frames(game_dir / "tracking" / f"{game}.jsonl.bz2")):
        if index % step:
            continue
        ball = ball_of(frame)
        people = players_of(frame, roster)
        if ball is None or len(people) < 18:
            continue
        crowds.append(people)
        balls.append(ball)
    return add_speeds(crowds), balls


def training_rows(crowds: list[list[dict]], balls: list[tuple[float, float, float]]):
    """Features and labels. A frame where nobody is near the ball teaches nothing."""
    rows, labels, groups = [], [], []
    for index, (people, ball) in enumerate(zip(crowds, balls)):
        spots = np.array([[p["pitch_x"], p["pitch_y"]] for p in people])
        distance = np.linalg.norm(spots - np.array(ball[:2]), axis=1)
        nearest = int(np.argmin(distance))
        if distance[nearest] > NEAR_M:
            continue
        features = frame_features(people)
        rows.append(features)
        mark = np.zeros(len(people), dtype=int)
        mark[nearest] = 1
        labels.append(mark)
        groups.append(np.full(len(people), index))
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros(0), np.zeros(0)
    return np.vstack(rows), np.concatenate(labels), np.concatenate(groups)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--games", nargs="+", required=True)
    parser.add_argument("--step", type=int, default=3, help="use every Nth frame")
    parser.add_argument("--out", type=Path, default=Path("models/ball_holder.joblib"))
    args = parser.parse_args()

    features, labels = [], []
    for game in args.games:
        crowds, balls = read_match(args.data, game, args.step)
        rows, marks, _ = training_rows(crowds, balls)
        features.append(rows)
        labels.append(marks)
        print(f"{game}: {len(rows)} rows")

    x = np.vstack(features)
    y = np.concatenate(labels)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                           min_samples_leaf=40, random_state=0)
    model.fit(x, y)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dump({"model": model, "features": FEATURE_NAMES}, args.out)
    print(f"trained on {len(y)} rows from {len(args.games)} matches -> {args.out}")


if __name__ == "__main__":
    main()
