"""One match in, one page of numbers out: zones, shape, space and phases.

This is the report the rest of the library exists to produce. It takes about a frame a
second — a hundred-odd minutes of football becomes six thousand snapshots, which is plenty
for averages and cheap enough to run on a laptop.

    python tools/match_report.py --data data/pff --game 10503 --out artifacts/report_10503.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from football_intelligence.game_phases import block_height, phase_minutes, phase_series
from football_intelligence.pitch_zones import third, zone_name
from football_intelligence.space_metrics import SpaceConfig, area_time, pressure_on_everyone
from football_intelligence.team_shape import team_shape
from pff_data import add_speeds, ball_of, load_roster, players_of, read_frames

FPS = 29.97


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--game", required=True)
    parser.add_argument("--every", type=float, default=1.0, help="seconds between snapshots")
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
    ball_xy = np.array(balls)

    # where the ball spent the match
    zones = Counter(zone_name(ball_xy))
    thirds = Counter(third(ball_xy))

    # the shape each side held
    shapes = {"home": [], "away": []}
    blocks = {"home": [], "away": []}
    for people in crowds:
        for side, right in (("home", True), ("away", False)):
            spots = [(p["pitch_x"], p["pitch_y"]) for p in people if p["team"] == side]
            if len(spots) < 8:
                continue
            shapes[side].append(team_shape(spots, attacking_right=right))
            blocks[side].append(block_height(spots, attacking_right=right))

    # space, on a thinner sample: the grid is the expensive part
    thin = crowds[::10]
    thin_times = times[::10]
    owned = area_time(thin, thin_times, config=SpaceConfig(grid_m=3.0))
    pressure = [value for people in thin for value in pressure_on_everyone(people).values()]

    # phases, from who is nearest the ball
    holder_team = []
    for people, ball in zip(crowds, ball_xy):
        spots = np.array([[p["pitch_x"], p["pitch_y"]] for p in people])
        near = int(np.argmin(np.linalg.norm(spots - ball, axis=1)))
        holder_team.append(people[near]["team"])
    phases = phase_series(times, ball_xy, holder_team, {"home": True, "away": False})

    def summarise(side: str) -> dict:
        rows = shapes[side]
        return {
            "width_m": round(float(np.median([s.width_m for s in rows])), 1),
            "depth_m": round(float(np.median([s.depth_m for s in rows])), 1),
            "back_line_from_own_goal_m": round(52.5 + float(np.median([s.back_line_m for s in rows])), 1),
            "block": Counter(blocks[side]).most_common(1)[0][0],
        }

    report = {
        "game": args.game,
        "snapshots": len(crowds),
        "minutes_of_tracking": round(len(crowds) * args.every / 60, 1),
        "ball_in_thirds_pct": {k: round(100 * v / len(ball_xy), 1) for k, v in thirds.most_common()},
        "ball_top_zones_pct": {k: round(100 * v / len(ball_xy), 1) for k, v in zones.most_common(5)},
        "home": summarise("home"),
        "away": summarise("away"),
        "median_space_per_player_m2": round(
            float(np.median(list(owned.values())) / max(1e-9, thin_times[-1] - thin_times[0])), 0),
        "median_seconds_to_pressure": round(float(np.median(pressure)), 2),
        "phase_minutes": phase_minutes(times, phases),
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
