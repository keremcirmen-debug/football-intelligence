from __future__ import annotations

import numpy as np

from football_intelligence.key_moments import MomentConfig, as_clips, find_moments, score_window

RIGHT = {"home": True, "away": False}


def _player(pid: int, x: float, y: float, team: str, vx: float = 0.0, vy: float = 0.0) -> dict:
    return {"player_id": pid, "pitch_x": x, "pitch_y": y, "team": team, "vx": vx, "vy": vy}


def _away_block(back: float) -> list[dict]:
    """An away side defending the right-hand goal: back line, midfield, two forwards."""
    rows = [(back + 25.0, 0.0)]                                  # keeper
    rows += [(back, y) for y in (-20.0, -7.0, 7.0, 20.0)]        # back four
    rows += [(back - 18.0, y) for y in (-20.0, -7.0, 7.0, 20.0)] # midfield
    rows += [(back - 36.0, y) for y in (-7.0, 7.0)]              # forwards
    return [_player(200 + i, x, y, "away") for i, (x, y) in enumerate(rows)]


def _home_side(carrier_x: float) -> list[dict]:
    rows = [(carrier_x, 0.0), (-45.0, 0.0), (-20.0, -15.0), (-20.0, 15.0),
            (0.0, -20.0), (0.0, 20.0), (10.0, -8.0), (10.0, 8.0),
            (25.0, -12.0), (25.0, 12.0), (30.0, 0.0)]
    return [_player(100 + i, x, y, "home") for i, (x, y) in enumerate(rows)]


def test_a_ball_that_breaks_lines_scores_and_says_so():
    times = [0.0, 2.0, 4.0]
    ball = np.array([[-30.0, 0.0], [0.0, 0.0], [25.0, 0.0]])
    frames = [_home_side(-30.0) + _away_block(20.0),
              _home_side(0.0) + _away_block(20.0),
              _home_side(25.0) + _away_block(20.0)]
    moment = score_window(times, ball, frames, RIGHT)
    assert moment.score > 0
    assert any("line" in reason for reason in moment.reasons)


def test_a_square_ball_in_the_middle_of_nowhere_scores_nothing():
    times = [0.0, 2.0, 4.0]
    ball = np.array([[-30.0, -5.0], [-30.0, 0.0], [-30.0, 5.0]])
    frames = [_home_side(-30.0) + _away_block(20.0)] * 3
    assert score_window(times, ball, frames, RIGHT).score == 0.0


def test_losing_the_ball_high_up_scores_more_than_losing_it_deep():
    times = [0.0, 2.0]
    high_ball = np.array([[25.0, 4.0], [33.0, 4.0]])
    deep_ball = np.array([[-40.0, 4.0], [-38.0, 4.0]])
    # an away player standing on the ball at the end of the window = possession changed hands
    high = [_home_side(25.0) + _away_block(20.0),
            _home_side(25.0) + _away_block(20.0) + [_player(299, 33.0, 4.0, "away")]]
    deep = [_home_side(-40.0) + _away_block(20.0),
            _home_side(-40.0) + _away_block(20.0) + [_player(299, -38.0, 4.0, "away")]]
    high_score = score_window(times, high_ball, high, RIGHT)
    deep_score = score_window(times, deep_ball, deep, RIGHT)
    assert high_score.score > deep_score.score
    assert any("high up" in reason for reason in high_score.reasons)


def test_pressure_closing_in_fast_is_picked_up():
    times = [0.0, 1.0, 2.0]
    ball = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    frames = []
    for distance in (14.0, 8.0, 2.0):
        away = _away_block(20.0) + [_player(299, distance, 0.0, "away")]
        frames.append(_home_side(0.0) + away)
    moment = score_window(times, ball, frames, RIGHT)
    assert any("pressure" in reason for reason in moment.reasons)
    assert moment.detail["pressure"]["per_second"] > 0


def test_the_whole_match_is_ranked_best_first():
    times = list(np.arange(0, 40.0, 2.0))
    ball, frames = [], []
    for index, _ in enumerate(times):
        # the ball sits still, then is driven the length of the pitch in the middle of the window
        x = -30.0 if index < 8 else (-30.0 + (index - 8) * 8.0)
        x = min(x, 30.0)
        ball.append([x, 0.0])
        frames.append(_home_side(x) + _away_block(20.0))
    moments = find_moments(times, np.array(ball), frames, RIGHT)
    assert moments
    assert moments[0].score >= moments[-1].score
    assert all(moment.reasons for moment in moments)


def test_moments_become_clips_with_the_run_up_included():
    times = [10.0, 12.0, 14.0]
    ball = np.array([[-30.0, 0.0], [0.0, 0.0], [25.0, 0.0]])
    frames = [_home_side(-30.0) + _away_block(20.0),
              _home_side(0.0) + _away_block(20.0),
              _home_side(25.0) + _away_block(20.0)]
    clips = as_clips([score_window(times, ball, frames, RIGHT)], lead_s=3.0, tail_s=2.0)
    assert clips[0]["from_s"] == 7.0 and clips[0]["to_s"] == 16.0
    assert clips[0]["why"]


def test_a_short_or_empty_match_does_not_crash():
    assert find_moments([], np.zeros((0, 2)), [], RIGHT) == []
    assert score_window([0.0], np.array([[0.0, 0.0]]), [[]], RIGHT).score == 0.0


def test_the_top_n_setting_is_respected():
    times = list(np.arange(0, 60.0, 2.0))
    ball = np.array([[-30.0 + (i % 8) * 8.0, 0.0] for i in range(len(times))])
    frames = [_home_side(float(x)) + _away_block(20.0) for x, _ in ball]
    moments = find_moments(times, ball, frames, RIGHT, MomentConfig(top_n=3))
    assert len(moments) <= 3
