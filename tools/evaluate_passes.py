"""Score the possession rules against PFF's own event list.

The question is narrow and checkable: on passes the provider has labelled, does the rule
agree about what happened and who got the ball? Everything is answered inside one pass over
the tracking file, so a sweep of settings costs one read, not one read per setting.

    python tools/evaluate_passes.py --data data/pff --games 10503 10504 10505
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from football_intelligence.possession_rule import (
    COMPLETED, TURNOVER, OutcomeConfig, resolve_with_outcome,
)
from pff_data import ball_of, load_events, load_roster, passes, players_of, read_frames

LOOK_AHEAD = 150


def windows(game_dir: Path, game: str, roster: dict, smoothed: bool = False):
    """Walk the match once, handing back a window of frames around each labelled pass."""
    wanted = {row["frame"]: row for row in passes(load_events(game_dir / "events" / f"{game}.json"))}
    if not wanted:
        return
    buffer: list[tuple[int, tuple[float, float, float], list[dict]]] = []
    pending: list[tuple[int, dict]] = []
    for frame in read_frames(game_dir / "tracking" / f"{game}.jsonl.bz2"):
        number = frame.get("frameNum")
        ball = ball_of(frame)
        if number is None or ball is None:
            continue
        buffer.append((number, ball, players_of(frame, roster, smoothed)))
        if number in wanted:
            pending.append((len(buffer) - 1, wanted[number]))
        ready = [item for item in pending if len(buffer) - item[0] > LOOK_AHEAD]
        for index, event in ready:
            yield buffer[index: index + LOOK_AHEAD + 1], event
            pending.remove((index, event))
        if not pending and len(buffer) > LOOK_AHEAD:
            buffer = buffer[-1:]
            pending = []


def score(game_dir: Path, games: list[str], config: OutcomeConfig, smoothed: bool) -> dict:
    tally = {"passes": 0, "answered": 0, "right_result": 0,
             "receiver_answered": 0, "receiver_right": 0,
             "called_complete": 0, "really_complete": 0}
    for game in games:
        roster = load_roster(game_dir / "rosters" / f"{game}.json")
        for window, event in windows(game_dir, game, roster, smoothed):
            frames = [number for number, _, _ in window]
            ball = np.array([[b[0], b[1]] for _, b, _ in window])
            heights = [b[2] for _, b, _ in window]
            crowd = {number: people for number, _, people in window}
            passer = int(event["passer"])
            team = next((p["team"] for p in window[0][2] if p["player_id"] == passer), None)
            out = resolve_with_outcome(frames, ball, crowd, 0, passer, team, config, heights)
            tally["passes"] += 1
            truth_complete = event["outcome"] == "C"
            if out.kind in (COMPLETED, TURNOVER):
                tally["answered"] += 1
                if (out.kind == COMPLETED) == truth_complete:
                    tally["right_result"] += 1
                if out.kind == COMPLETED:
                    tally["called_complete"] += 1
                    tally["really_complete"] += int(truth_complete)
                if event["receiver"]:
                    tally["receiver_answered"] += 1
                    tally["receiver_right"] += int(out.receiver_id == int(event["receiver"]))
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="folder holding tracking/, events/, rosters/")
    parser.add_argument("--games", nargs="+", required=True)
    parser.add_argument("--reach", type=float, nargs="+", default=[1.5])
    parser.add_argument("--hold", type=int, nargs="+", default=[6])
    parser.add_argument("--height", type=float, nargs="+", default=[1.0])
    parser.add_argument("--claim-speed", type=float, nargs="+", default=[8.0])
    parser.add_argument("--smoothed", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    results = []
    for reach in args.reach:
        for hold in args.hold:
            for height in args.height:
                for speed in args.claim_speed:
                    config = OutcomeConfig(reach_m=reach, hold_frames=hold,
                                           max_height_m=height, claim_speed_mps=speed)
                    tally = score(args.data, args.games, config, args.smoothed)
                    total = max(1, tally["passes"])
                    answered = max(1, tally["answered"])
                    results.append({
                        "reach_m": reach, "hold_frames": hold, "max_height_m": height,
                        "claim_speed_mps": speed,
                        "passes": tally["passes"],
                        "answered_pct": round(100 * tally["answered"] / total, 1),
                        "result_right_pct": round(100 * tally["right_result"] / answered, 1),
                        "receiver_right_pct": round(
                            100 * tally["receiver_right"] / max(1, tally["receiver_answered"]), 1),
                        "complete_precision_pct": round(
                            100 * tally["really_complete"] / max(1, tally["called_complete"]), 1),
                    })
                    print(json.dumps(results[-1]))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
