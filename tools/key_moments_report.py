"""Rank a match's passages of play and print the ones worth watching.

This is the tool the project exists for. It takes a match, finds the passages where something
actually happened, and prints them with timestamps and the reason each was picked, so an
analyst opens the footage at minute 63 rather than minute 1.

    python tools/key_moments_report.py --data data/pff --game 10503 --top 20

Output is a list of clip boundaries in seconds from the first tracked frame, which is what a
video cutter needs. Nothing about it is specific to PFF: swap the loader and it runs on any
source of positions, including positions recovered from footage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from football_intelligence.key_moments import MomentConfig, as_clips, find_moments
from pff_data import add_speeds, ball_of, load_roster, players_of, read_frames

FPS = 29.97


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--game", required=True)
    parser.add_argument("--every", type=float, default=0.5, help="seconds between samples")
    parser.add_argument("--window", type=float, default=4.0, help="seconds per passage")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    roster = load_roster(args.data / "rosters" / f"{args.game}.json")
    step = max(1, int(round(args.every * FPS)))

    crowds, balls, times = [], [], []
    for index, frame in enumerate(read_frames(args.data / "tracking" / f"{args.game}.jsonl.bz2")):
        if index % step:
            continue
        ball = ball_of(frame)
        people = players_of(frame, roster)
        if ball is None or len(people) < 18:
            continue
        crowds.append(people)
        balls.append(ball[:2])
        times.append(index / FPS)
    crowds = add_speeds(crowds, fps=FPS / step)

    moments = find_moments(
        times, np.array(balls), crowds,
        {"home": True, "away": False},
        MomentConfig(window_s=args.window, overlap_s=args.window / 2, top_n=args.top),
    )
    clips = as_clips(moments)

    print(f"{args.game}: {len(times)} samples, {len(clips)} passages worth a look\n")
    for clip in clips:
        minute, second = divmod(int(clip["from_s"]), 60)
        print(f"  {minute:3d}:{second:02d}  score {clip['score']:5.1f}  {clip['why']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(clips, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
