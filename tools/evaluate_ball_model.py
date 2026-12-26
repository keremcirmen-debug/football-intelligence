"""How close does the model get to the ball, on matches it has never seen?

Two numbers are reported, because they say different things:

  * right player — how often the highest-scoring player really has the ball;
  * metres — how far the guessed ball is from the real one.

The second is the one that matters for a video pipeline: being a few metres out still tells
you where to look.

    python tools/evaluate_ball_model.py --data data/pff --games 10504 10507 --model models/ball_holder.joblib
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import load

from football_intelligence.ball_features import frame_features
from train_ball_model import NEAR_M, read_match


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--games", nargs="+", required=True)
    parser.add_argument("--model", type=Path, default=Path("models/ball_holder.joblib"))
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    model = load(args.model)["model"]
    right, inside_five, total = 0, 0, 0
    errors, top_three = [], 0
    for game in args.games:
        crowds, balls = read_match(args.data, game, args.step)
        for people, ball in zip(crowds, balls):
            spots = np.array([[p["pitch_x"], p["pitch_y"]] for p in people])
            truth = np.linalg.norm(spots - np.array(ball[:2]), axis=1)
            if truth.min() > NEAR_M:
                continue
            scores = model.predict_proba(frame_features(people))[:, 1]
            order = np.argsort(-scores)
            guess, actual = int(order[0]), int(np.argmin(truth))
            total += 1
            right += int(guess == actual)
            top_three += int(actual in order[:3])
            miss = float(np.linalg.norm(spots[guess] - np.array(ball[:2])))
            errors.append(miss)
            inside_five += int(miss <= 5.0)

    result = {
        "frames": total,
        "right_player_pct": round(100 * right / max(1, total), 1),
        "in_top_three_pct": round(100 * top_three / max(1, total), 1),
        "median_error_m": round(float(np.median(errors)) if errors else 0.0, 1),
        "within_5m_pct": round(100 * inside_five / max(1, total), 1),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
