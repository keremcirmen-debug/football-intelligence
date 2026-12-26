"""Cutting a match into the moments people actually talk about.

A number for a whole match hides the match. "He covered 11 km" says nothing; "he covered
2.1 km in the five seconds after his team lost the ball" is a scouting report. So every
measurement has to be reported inside a phase, and the phases have to be found first.

A large share of a match is dead ball, and that part is thrown away before anything is
counted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pitch_zones import Pitch, facing, team_lines

DEAD = "dead_ball"
BUILD_UP = "build_up"
ATTACKING_TRANSITION = "attacking_transition"
DEFENSIVE_TRANSITION = "defensive_transition"
SETTLED_ATTACK = "settled_attack"
UNCLEAR = "unclear"


@dataclass(frozen=True)
class PhaseConfig:
    transition_s: float = 5.0      # how long a change of hands counts as a transition
    own_third_m: float = 17.5      # a third of a half, from the halfway line back
    margin_m: float = 0.3          # how far over the line the ball must be to be out


def ball_is_dead(ball_xy, pitch: Pitch = Pitch(), config: PhaseConfig = PhaseConfig()) -> np.ndarray:
    spot = np.asarray(ball_xy, dtype=float).reshape(-1, 2)
    return (np.abs(spot[:, 0]) > pitch.half_length + config.margin_m) | (
        np.abs(spot[:, 1]) > pitch.half_width + config.margin_m
    )


def dead_ball_series(
    times_s,
    ball_xy,
    pitch: Pitch = Pitch(),
    config: PhaseConfig = PhaseConfig(),
    still_speed_mps: float = 0.6,
    still_seconds: float = 2.0,
) -> np.ndarray:
    """Frames where the ball is not in play.

    Two ways a ball is dead: it has crossed a line, or it is sitting on the grass waiting
    for somebody to take a free kick. The second is most of it — a ball that has not moved
    for two seconds is not in play, whatever part of the pitch it is on.
    """
    times_s = np.asarray(times_s, dtype=float)
    spot = np.asarray(ball_xy, dtype=float).reshape(-1, 2)
    dead = ball_is_dead(spot, pitch, config)
    if len(spot) < 3:
        return dead
    steps = np.diff(times_s)
    steps[steps <= 0] = np.nan
    speed = np.linalg.norm(np.diff(spot, axis=0), axis=1) / steps
    still = np.concatenate([[True], speed < still_speed_mps])
    start = None
    for index in range(len(still) + 1):
        quiet = bool(still[index]) if index < len(still) else False
        if quiet and start is None:
            start = index
        elif not quiet and start is not None:
            if times_s[index - 1] - times_s[start] >= still_seconds:
                dead[start:index] = True
            start = None
    if start is not None and times_s[-1] - times_s[start] >= still_seconds:
        dead[start:] = True
    return dead


def hold_spells(labels: list, min_frames: int) -> list:
    """Drop spells too short to be real, handing those frames to the spell before them.

    Without this the ball appears to change hands several times a second, and every one of
    those changes would be counted as a transition.
    """
    out = list(labels)
    start = 0
    for index in range(1, len(out) + 1):
        if index == len(out) or out[index] != out[start]:
            if index - start < min_frames:
                fill = out[start - 1] if start else (out[index] if index < len(out) else out[start])
                for position in range(start, index):
                    out[position] = fill
            start = index
    return out


def phase_series(
    times_s,
    ball_xy,
    holder_team: list[str | None],
    attacking_right: dict[str, bool] | None = None,
    pitch: Pitch = Pitch(),
    config: PhaseConfig = PhaseConfig(),
) -> list[str]:
    """One phase name per frame, from the ball and who has it.

    `holder_team` is the side in possession at each frame, or None when the ball is nobody's.
    `attacking_right` says which way each side is playing, so "own third" means the right end.
    """
    times_s = np.asarray(times_s, dtype=float)
    spot = np.asarray(ball_xy, dtype=float).reshape(-1, 2)
    dead = dead_ball_series(times_s, spot, pitch, config)
    attacking_right = attacking_right or {}

    out: list[str] = []
    last_team: str | None = None
    changed_at: float | None = None
    for index, team in enumerate(holder_team):
        if dead[index]:
            out.append(DEAD)
            continue
        if team is None:
            out.append(out[-1] if out and out[-1] != DEAD else UNCLEAR)
            continue
        if team != last_team:
            if last_team is not None:
                changed_at = times_s[index]
            last_team = team
        fresh = changed_at is not None and times_s[index] - changed_at <= config.transition_s
        x = spot[index, 0] if attacking_right.get(team, True) else -spot[index, 0]
        if fresh:
            out.append(ATTACKING_TRANSITION)
        elif x < -config.own_third_m:
            out.append(BUILD_UP)
        elif x > 0:
            out.append(SETTLED_ATTACK)
        else:
            out.append(BUILD_UP)
    return out


def defensive_phase(attacking_phase: str) -> str:
    """The same moment, seen by the team without the ball."""
    if attacking_phase == ATTACKING_TRANSITION:
        return DEFENSIVE_TRANSITION
    return attacking_phase


def block_height(points, attacking_right: bool = True, pitch: Pitch = Pitch()) -> str:
    """High, middle or low block, from where the defending team's back line stands."""
    lines = team_lines(points, attacking_right)
    from_own_goal = pitch.half_length + lines.defence_m
    if from_own_goal >= 45.0:
        return "high_block"
    if from_own_goal >= 30.0:
        return "mid_block"
    return "low_block"


def restart_kind(ball_xy, attacking_right: bool = True, pitch: Pitch = Pitch()) -> str:
    """What the ball went out for, from where it crossed the line."""
    spot = facing(ball_xy, attacking_right)[0]
    x, y = float(spot[0]), float(spot[1])
    if abs(y) > pitch.half_width and abs(x) <= pitch.half_length:
        return "throw_in"
    if x > pitch.half_length:
        return "corner_or_goal_kick"
    if x < -pitch.half_length:
        return "corner_or_goal_kick"
    return "free_kick"


def phase_minutes(times_s, phases: list[str]) -> dict[str, float]:
    """How long the match spent in each phase, in minutes."""
    times_s = np.asarray(times_s, dtype=float)
    totals: dict[str, float] = {}
    for index, name in enumerate(phases):
        if index + 1 < len(times_s):
            step = float(times_s[index + 1] - times_s[index])
        else:
            step = float(times_s[index] - times_s[index - 1]) if index else 0.0
        if step <= 0 or step > 5:
            continue  # a gap in the data is not time spent in a phase
        totals[name] = totals.get(name, 0.0) + step / 60
    return {k: round(v, 1) for k, v in sorted(totals.items(), key=lambda item: -item[1])}
