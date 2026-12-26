from __future__ import annotations

from football_intelligence.decision_quality import (
    CLOSED,
    HALF_TURNED,
    OPEN,
    DecisionConfig,
    best_option,
    decision_score,
    pass_options,
    receiving_orientation,
    safest_and_boldest,
    turned_forward,
)


def _player(pid: int, x: float, y: float, team: str = "home", vx: float = 0.0, vy: float = 0.0) -> dict:
    return {"player_id": pid, "pitch_x": x, "pitch_y": y, "team": team, "vx": vx, "vy": vy}


def _situation() -> list[dict]:
    """A carrier with three choices: square, forward into space, and forward through a crowd."""
    return [
        _player(1, 0.0, 0.0),             # on the ball
        _player(2, 0.0, -12.0),           # square, safe, no progress
        _player(3, 25.0, 2.0),            # forward into space
        _player(4, 20.0, 20.0),           # forward but screened
        _player(90, 10.0, 18.0, "away"),  # screening player 4
        _player(91, 12.0, 19.0, "away"),
        _player(92, 40.0, 0.0, "away"),   # a long way from everything
    ]


def test_every_team_mate_in_range_becomes_an_option():
    options = pass_options(_situation(), carrier_id=1)
    assert sorted(option.receiver_id for option in options) == [2, 3, 4]


def test_options_come_back_best_first():
    options = pass_options(_situation(), carrier_id=1)
    assert options == sorted(options, key=lambda option: -option.value)
    assert best_option(options).receiver_id == 3   # forward into space


def test_a_screened_pass_is_less_likely_to_arrive_than_an_open_one():
    options = {option.receiver_id: option for option in pass_options(_situation(), carrier_id=1)}
    assert options[4].completion < options[3].completion


def test_a_forward_pass_is_worth_more_than_a_square_one():
    options = {option.receiver_id: option for option in pass_options(_situation(), carrier_id=1)}
    assert options[3].progress.metres_gained > options[2].progress.metres_gained
    assert options[3].value > options[2].value


def test_playing_the_best_ball_scores_a_gap_of_zero():
    options = pass_options(_situation(), carrier_id=1)
    out = decision_score(options, chosen_id=options[0].receiver_id)
    assert out["picked_best"] and out["chosen_rank"] == 1 and out["gap"] == 0.0


def test_playing_a_lesser_ball_leaves_value_on_the_pitch():
    options = pass_options(_situation(), carrier_id=1)
    out = decision_score(options, chosen_id=2)   # the square ball
    assert not out["picked_best"]
    assert out["chosen_rank"] > 1
    assert out["gap"] > 0


def test_a_pass_to_nobody_on_the_list_is_reported_as_unranked():
    options = pass_options(_situation(), carrier_id=1)
    out = decision_score(options, chosen_id=404)
    assert out["chosen_rank"] is None and out["picked_best"] is False


def test_no_options_is_answered_rather_than_crashing():
    out = decision_score([], chosen_id=2)
    assert out["options"] == 0 and out["gap"] is None
    assert pass_options([_player(1, 0.0, 0.0)], carrier_id=1) == []
    assert pass_options(_situation(), carrier_id=999) == []


def test_a_pass_further_than_the_limit_is_not_an_option():
    far = _situation() + [_player(5, 49.0, 0.0)]
    options = pass_options(far, carrier_id=1, config=DecisionConfig(max_pass_m=30.0))
    assert 5 not in [option.receiver_id for option in options]


def test_the_safest_and_the_boldest_are_the_two_ends_of_the_choice():
    safe, bold = safest_and_boldest(pass_options(_situation(), carrier_id=1))
    assert safe.completion >= bold.completion or bold.progress.packing_value >= safe.progress.packing_value
    assert safest_and_boldest([]) == (None, None)


def test_a_player_running_at_goal_is_open():
    assert receiving_orientation(_player(1, 0.0, 0.0, vx=5.0)) == OPEN
    assert receiving_orientation(_player(1, 0.0, 0.0, vx=-5.0)) == CLOSED
    assert receiving_orientation(_player(1, 0.0, 0.0, vy=5.0)) == HALF_TURNED


def test_a_standing_player_is_not_guessed_at():
    assert receiving_orientation(_player(1, 0.0, 0.0)) == HALF_TURNED


def test_direction_of_play_turns_the_orientation_round():
    facing_right = _player(1, 0.0, 0.0, vx=5.0)
    assert receiving_orientation(facing_right, attacking_right=False) == CLOSED


def test_turning_out_of_trouble_is_recognised():
    before = _player(1, 0.0, 0.0, vx=-4.0)   # taking it facing his own goal
    after = _player(1, 0.0, 0.0, vx=4.0)     # and turning out
    assert turned_forward(before, after)
    assert not turned_forward(after, after)
