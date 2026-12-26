from __future__ import annotations

import numpy as np

from football_intelligence.pressure import (
    Pressure,
    PressureConfig,
    carrier_pressure,
    pressure_profile,
    pressure_ramp,
    pressure_series,
    ramp_into,
)


def _player(pid: int, x: float, y: float, team: str = "home", vx: float = 0.0, vy: float = 0.0) -> dict:
    return {"player_id": pid, "pitch_x": x, "pitch_y": y, "team": team, "vx": vx, "vy": vy}


def test_a_closer_opponent_means_more_pressure():
    carrier = _player(1, 0.0, 0.0)
    close = carrier_pressure(carrier, [_player(9, 3.0, 0.0, "away")])
    far = carrier_pressure(carrier, [_player(9, 13.0, 0.0, "away")])
    assert close.score > far.score
    assert close.seconds_to_arrival < far.seconds_to_arrival


def test_an_opponent_beyond_the_radius_is_not_pressing():
    out = carrier_pressure(_player(1, 0.0, 0.0), [_player(9, 30.0, 0.0, "away")])
    assert out.count == 0 and out.score == 0.0
    assert np.isfinite(out.seconds_to_arrival)   # he can still get there eventually


def test_three_opponents_press_harder_than_one_at_the_same_distance():
    carrier = _player(1, 0.0, 0.0)
    one = carrier_pressure(carrier, [_player(9, 5.0, 0.0, "away")])
    three = carrier_pressure(carrier, [_player(9, 5.0, 0.0, "away"),
                                       _player(8, 0.0, 5.0, "away"),
                                       _player(7, -5.0, 0.0, "away")])
    assert three.score > one.score
    assert three.count == 3


def test_an_opponent_on_the_goal_side_counts_for_more():
    carrier = _player(1, 0.0, 0.0)
    ahead = carrier_pressure(carrier, [_player(9, 5.0, 0.0, "away")], attacking_right=True)
    behind = carrier_pressure(carrier, [_player(9, -5.0, 0.0, "away")], attacking_right=True)
    assert ahead.score > behind.score


def test_nobody_on_the_pitch_is_no_pressure():
    out = carrier_pressure(_player(1, 0.0, 0.0), [])
    assert out.count == 0 and out.seconds_to_arrival == float("inf")
    assert not out.is_pressed


def test_the_pressed_threshold():
    assert Pressure(1.2, 2, 1.0).is_pressed
    assert not Pressure(2.6, 1, 0.2).is_pressed


def test_pressure_is_read_for_whoever_has_the_ball():
    frames = [[_player(1, 0.0, 0.0), _player(9, 4.0, 0.0, "away")]] * 3
    series = pressure_series(frames, [1, 1, None])
    assert series[0] is not None and series[2] is None


def test_a_ramp_rises_when_opponents_are_closing_in():
    times = [0.0, 1.0, 2.0]
    frames = [
        [_player(1, 0.0, 0.0), _player(9, 12.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 7.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 2.0, 0.0, "away")],
    ]
    series = pressure_series(frames, [1, 1, 1])
    ramp = pressure_ramp(times, series)
    assert ramp[-1] > 0            # pressure arriving
    assert ramp[-1] > ramp[1]      # and arriving faster as he gets closer


def test_a_ramp_falls_when_the_player_escapes():
    times = [0.0, 1.0, 2.0]
    frames = [
        [_player(1, 0.0, 0.0), _player(9, 2.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 8.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 14.0, 0.0, "away")],
    ]
    ramp = pressure_ramp(times, pressure_series(frames, [1, 1, 1]))
    assert ramp[-1] < 0


def test_the_ramp_into_a_touch_reports_where_it_came_from():
    times = [0.0, 1.0, 2.0, 3.0]
    frames = [
        [_player(1, 0.0, 0.0), _player(9, 14.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 10.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 6.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 2.0, 0.0, "away")],
    ]
    series = pressure_series(frames, [1] * 4)
    out = ramp_into(times, series, index=3, window_s=2.0)
    assert out["to"] > out["from"]
    assert out["per_second"] > 0


def test_the_arrival_time_ramp_reads_the_same_way_round():
    times = [0.0, 1.0, 2.0]
    frames = [
        [_player(1, 0.0, 0.0), _player(9, 20.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 10.0, 0.0, "away")],
        [_player(1, 0.0, 0.0), _player(9, 3.0, 0.0, "away")],
    ]
    series = pressure_series(frames, [1, 1, 1])
    # arrival time is falling, which is pressure rising: the ramp must be positive
    assert pressure_ramp(times, series, field="seconds_to_arrival")[-1] > 0


def test_the_profile_has_one_number_per_bucket():
    times = list(np.arange(0, 10.5, 0.5))
    frames = [[_player(1, 0.0, 0.0), _player(9, 14.0 - i * 0.5, 0.0, "away")]
              for i in range(len(times))]
    series = pressure_series(frames, [1] * len(times))
    profile = pressure_profile(times, series, end_index=len(times) - 1, seconds=10.0, buckets=5)
    assert len(profile) == 5
    assert profile[-1] > profile[0]   # the press tightening towards the end


def test_a_config_with_no_goal_side_bonus_treats_both_sides_alike():
    flat = PressureConfig(goal_side_bonus=0.0)
    carrier = _player(1, 0.0, 0.0)
    ahead = carrier_pressure(carrier, [_player(9, 5.0, 0.0, "away")], config=flat)
    behind = carrier_pressure(carrier, [_player(9, -5.0, 0.0, "away")], config=flat)
    assert abs(ahead.score - behind.score) < 1e-9
