"""A runnable tour of the library on a made-up passage of play — no data needed.

The real measurements come from thousands of World Cup passes (see docs/results.md); that
data is licensed and cannot be shipped here. This script exists so the code can be run and
read in thirty seconds:

    python examples/demo.py
"""
from __future__ import annotations

import numpy as np

from football_intelligence.ball_features import FEATURE_NAMES, frame_features
from football_intelligence.ball_from_players import best_holder, holder_sequence
from football_intelligence.game_phases import block_height, phase_minutes, phase_series
from football_intelligence.pitch_zones import team_lines, zone_name
from football_intelligence.decision_quality import (
    decision_score, pass_options, receiving_orientation,
)
from football_intelligence.key_moments import as_clips, find_moments
from football_intelligence.possession_rule import COMPLETED, OutcomeConfig, resolve_with_outcome
from football_intelligence.pressure import carrier_pressure, pressure_ramp, pressure_series
from football_intelligence.progression import progression
from football_intelligence.space_metrics import SpaceConfig, control_areas, pressure_on_everyone
from football_intelligence.team_shape import team_shape

FPS = 30


def formation(back: float, width: float, team: str, start: int, attacking_right: bool) -> list[dict]:
    """A 4-4-2, as eleven dictionaries."""
    rows = [(back - 15.0, 0.0)]
    rows += [(back, y) for y in (-width / 2, -width / 6, width / 6, width / 2)]
    rows += [(back + 16.0, y) for y in (-width / 2, -width / 6, width / 6, width / 2)]
    rows += [(back + 32.0, y) for y in (-width / 6, width / 6)]
    sign = 1 if attacking_right else -1
    return [
        {"player_id": start + i, "pitch_x": sign * x, "pitch_y": sign * y,
         "team": team, "vx": 0.0, "vy": 0.0}
        for i, (x, y) in enumerate(rows)
    ]


def main() -> None:
    home = formation(-20.0, 40.0, "home", 100, attacking_right=True)
    away = formation(-23.0, 36.0, "away", 200, attacking_right=False)
    everyone = home + away

    print("== shape ==")
    shape = team_shape([(p["pitch_x"], p["pitch_y"]) for p in home])
    print(f"home: {shape.width_m:.0f} m wide, {shape.depth_m:.0f} m deep, "
          f"covering {shape.area_m2:.0f} m2")
    lines = team_lines([(p["pitch_x"], p["pitch_y"]) for p in away], attacking_right=False)
    print(f"away lines: back {lines.defence_m:.0f} m, gap to midfield {lines.defence_to_midfield_m:.0f} m, "
          f"{block_height([(p['pitch_x'], p['pitch_y']) for p in away], attacking_right=False)}")

    print("\n== space ==")
    areas = control_areas(everyone, config=SpaceConfig(grid_m=3.0))
    busiest = min(pressure_on_everyone(everyone).items(), key=lambda kv: kv[1])
    print(f"the free-est player owns {max(areas.values()):.0f} m2 of the pitch")
    print(f"player {busiest[0]} is pressed soonest: {busiest[1]:.1f} s")

    print("\n== a pass, and what became of it ==")
    # the left midfielder plays it square to the centre; both are home players
    passer, receiver = home[5], home[6]
    frames = list(range(60))
    start = np.array([passer["pitch_x"], passer["pitch_y"]])
    finish = np.array([receiver["pitch_x"], receiver["pitch_y"]])
    ball = np.array([start + (finish - start) * min(1.0, i / 25) for i in frames])
    crowd = {f: everyone for f in frames}
    out = resolve_with_outcome(frames, ball, crowd, 0, passer["player_id"], "home",
                               OutcomeConfig(reach_m=1.5, hold_frames=3, claim_speed_mps=0.0))
    print(f"ball struck in the {zone_name([start])[0]}, landed in the {zone_name([finish])[0]}")
    print(f"verdict: {out.kind} to player {out.receiver_id} "
          f"({'found his man' if out.kind == COMPLETED else 'see docs/results.md'})")

    print("\n== finding the ball without seeing it ==")
    # crowd the receiver: two opponents close him down, which is what gives him away
    pressed = [dict(p) for p in everyone]
    for index, player in enumerate(pressed):
        if player["team"] == "away" and index % 4 == 0:
            towards = finish - np.array([player["pitch_x"], player["pitch_y"]])
            length = np.linalg.norm(towards) or 1.0
            player["vx"], player["vy"] = (towards / length * 6.0)
    guess = best_holder(pressed)
    print(f"the players point at player {guess}; the ball was with {receiver['player_id']}")
    print("(on real matches these hand rules land a median 15.8 m from the ball; the learned"
          " model in ball_features.py gets to 7.0 m -- see docs/results.md)")
    print(f"{len(FEATURE_NAMES)} features per player, none of which touch the ball; "
          f"feature matrix {frame_features(pressed).shape}")
    print(f"as a sequence over 3 frames: {holder_sequence([pressed, pressed, pressed])}")

    print("\n== what that ball was worth ==")
    theirs = [(p["pitch_x"], p["pitch_y"]) for p in away]
    progress = progression(theirs, start, finish)
    print(f"{progress.metres_gained:.0f} m towards goal, {progress.bypassed} opponents bypassed "
          f"({progress.bypassed_defenders} of them defenders), {progress.lines_broken} line(s) broken")
    print(f"packing value {progress.packing_value:.0f}, progressive: {progress.progressive}")

    print("\n== pressure, and how fast it arrived ==")
    closing = []
    for distance in (14.0, 9.0, 4.0):
        crowd = [dict(p) for p in away]
        crowd.append({"player_id": 299, "pitch_x": passer["pitch_x"] + distance,
                      "pitch_y": passer["pitch_y"], "team": "away", "vx": -6.0, "vy": 0.0})
        closing.append([passer] + crowd)
    series = pressure_series(closing, [passer["player_id"]] * 3)
    ramp = pressure_ramp([0.0, 1.0, 2.0], series)
    now = carrier_pressure(passer, [p for p in closing[-1] if p["team"] == "away"])
    print(f"{now.count} opponents inside 15 m, quickest arrives in {now.seconds_to_arrival:.1f} s")
    print(f"pressure building at {ramp[-1]:+.2f} per second -- he can see it coming")

    print("\n== the decision: what else was on ==")
    options = pass_options(everyone, passer["player_id"])
    for option in options[:3]:
        print(f"  player {option.receiver_id}: {int(option.completion * 100)}% likely to arrive, "
              f"{option.progress.metres_gained:+.0f} m, worth {option.value:.1f}")
    verdict = decision_score(options, receiver["player_id"])
    rank = verdict["chosen_rank"]
    ending = {1: "st", 2: "nd", 3: "rd"}.get(rank, "th")
    print(f"he played the {rank}{ending} best of {verdict['options']} options; "
          f"left {verdict['gap']:.1f} worth of progress on the pitch")
    print(f"he received it {receiving_orientation(receiver).replace('_', '-')}")

    print("\n== moments worth watching ==")
    times_m = np.arange(0, 24.0, 2.0)
    march = []
    crowds = []
    for index, _ in enumerate(times_m):
        x = -35.0 + index * 7.0
        march.append([min(x, 30.0), 0.0])
        crowds.append(formation(x - 10.0, 40.0, "home", 100, True)
                      + formation(-23.0, 36.0, "away", 200, False))
    moments = find_moments(times_m, np.array(march), crowds, {"home": True, "away": False})
    for clip in as_clips(moments[:3]):
        print(f"  {clip['from_s']:.0f}-{clip['to_s']:.0f}s  score {clip['score']:4.1f}  {clip['why']}")

    print("\n== phases ==")
    times = np.arange(0, 30.0, 1.0)
    moving = np.stack([np.linspace(-40, 30, len(times)), np.sin(times) * 8], axis=1)
    phases = phase_series(times, moving, ["home"] * len(times), {"home": True})
    print(phase_minutes(times, phases))


if __name__ == "__main__":
    main()
