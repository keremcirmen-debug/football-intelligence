from __future__ import annotations

import numpy as np

from football_intelligence.game_phases import (
    ATTACKING_TRANSITION,
    BUILD_UP,
    DEAD,
    DEFENSIVE_TRANSITION,
    SETTLED_ATTACK,
    ball_is_dead,
    block_height,
    dead_ball_series,
    defensive_phase,
    hold_spells,
    phase_minutes,
    phase_series,
    restart_kind,
)


def test_a_ball_over_the_line_is_dead():
    assert ball_is_dead([(60.0, 0.0)])[0]
    assert ball_is_dead([(0.0, 40.0)])[0]
    assert not ball_is_dead([(0.0, 0.0)])[0]


def test_a_team_playing_out_from_the_back_is_building_up():
    times = np.arange(0, 10.0, 1.0)
    # the ball is passed about in the team's own third, so it keeps moving
    ball = np.stack([-40.0 + np.sin(times) * 3.0, np.cos(times) * 6.0], axis=1)
    phases = phase_series(times, ball, ["home"] * len(times), {"home": True})
    assert phases[-1] == BUILD_UP


def test_the_first_seconds_after_the_ball_changes_hands_are_a_transition():
    times = np.arange(0, 12.0, 1.0)
    ball = np.stack([20.0 + np.sin(times) * 4.0, np.cos(times) * 6.0], axis=1)
    holders = ["home"] * 4 + ["away"] * 8
    phases = phase_series(times, ball, holders, {"home": True, "away": False})
    assert phases[4] == ATTACKING_TRANSITION
    assert phases[5] == ATTACKING_TRANSITION
    assert phases[-1] != ATTACKING_TRANSITION


def test_the_other_side_of_a_transition_is_a_defensive_transition():
    assert defensive_phase(ATTACKING_TRANSITION) == DEFENSIVE_TRANSITION
    assert defensive_phase(BUILD_UP) == BUILD_UP


def test_settled_possession_in_the_other_half_is_a_settled_attack():
    times = np.arange(0, 20.0, 1.0)
    ball = np.stack([30.0 + np.sin(times) * 3.0, np.cos(times) * 6.0], axis=1)
    phases = phase_series(times, ball, ["home"] * len(times), {"home": True})
    assert phases[-1] == SETTLED_ATTACK


def test_the_ball_going_out_stops_the_phase():
    times = np.arange(0, 6.0, 1.0)
    ball = np.stack([np.array([0.0, 8.0, 20.0, 60.0, 61.0, 0.0]),
                     np.array([0.0, 3.0, 6.0, 9.0, 9.0, 0.0])], axis=1)
    phases = phase_series(times, ball, ["home"] * 6, {"home": True})
    assert phases[3] == DEAD and phases[4] == DEAD


def test_a_high_line_is_a_high_block():
    high = [(x, 0.0) for x in [-10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 20.0, 20.0, 25.0]]
    low = [(x, 0.0) for x in [-50.0, -40.0, -40.0, -40.0, -40.0, -30.0, -30.0, -30.0, -20.0, -20.0, -15.0]]
    assert block_height(high) == "high_block"
    assert block_height(low) == "low_block"


def test_the_ball_out_at_the_side_is_a_throw_in():
    assert restart_kind([(10.0, 35.0)]) == "throw_in"
    assert restart_kind([(54.0, 10.0)]) == "corner_or_goal_kick"


def test_phase_minutes_add_up():
    times = np.arange(0, 60.0, 1.0)
    phases = [DEAD] * 30 + [BUILD_UP] * 30
    totals = phase_minutes(times, phases)
    assert abs(sum(totals.values()) - 59 / 60) < 0.05
    assert totals[DEAD] > 0


def test_a_ball_sitting_still_on_the_grass_is_dead():
    times = np.arange(0, 10.0, 0.5)
    # rolled about for three seconds, then left standing for the rest
    ball = np.stack([np.where(times < 3.0, times * 4.0, 12.0), np.zeros(len(times))], axis=1)
    dead = dead_ball_series(times, ball)
    assert not dead[3]
    assert dead[-1]


def test_a_flicker_of_possession_is_swallowed_by_the_spell_around_it():
    labels = ["home"] * 10 + ["away"] * 2 + ["home"] * 10
    assert hold_spells(labels, 5) == ["home"] * 22
    assert hold_spells(labels, 2) == labels
