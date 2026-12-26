from __future__ import annotations

from football_intelligence.progression import (
    bypassed_opponents,
    is_progressive,
    lines_broken,
    player_lines,
    progression,
    receiving_credit,
)


def _back_four_and_midfield() -> list[tuple[float, float]]:
    """An opponent defending the right-hand goal: back line on +20, midfield on 0, front on -20."""
    keeper = [(45.0, 0.0)]
    defence = [(20.0, y) for y in (-20.0, -7.0, 7.0, 20.0)]
    middle = [(0.0, y) for y in (-20.0, -7.0, 7.0, 20.0)]
    front = [(-20.0, y) for y in (-7.0, 7.0)]
    return keeper + defence + middle + front


def test_players_are_labelled_by_the_line_they_stand_in():
    labels = player_lines(_back_four_and_midfield(), attacking_right=False)
    assert labels.count("attack") == 2          # their two forwards
    assert labels.count("defence") == 5         # keeper and back four


def test_a_pass_through_midfield_bypasses_the_midfielders():
    opponents = _back_four_and_midfield()
    passed, defenders = bypassed_opponents(opponents, (-10.0, 0.0), (10.0, 0.0))
    assert len(passed) >= 4                      # the four midfielders and the two forwards
    assert defenders == []                       # nobody from the last line was beaten


def test_a_pass_in_behind_beats_the_last_line():
    opponents = _back_four_and_midfield()
    passed, defenders = bypassed_opponents(opponents, (10.0, 0.0), (35.0, 0.0))
    assert len(defenders) >= 3                   # played through the back four


def test_a_square_ball_beats_nobody():
    opponents = _back_four_and_midfield()
    passed, defenders = bypassed_opponents(opponents, (0.0, -20.0), (0.0, 20.0))
    assert passed == [] and defenders == []


def test_lines_broken_counts_the_lines_the_ball_went_through():
    opponents = _back_four_and_midfield()
    assert lines_broken(opponents, (-30.0, 0.0), (-10.0, 0.0)) == 1   # past their forwards
    assert lines_broken(opponents, (-30.0, 0.0), (10.0, 0.0)) == 2    # and their midfield
    assert lines_broken(opponents, (-30.0, 0.0), (35.0, 0.0)) == 3    # and their defence
    assert lines_broken(opponents, (10.0, 0.0), (-10.0, 0.0)) == 0    # backwards


def test_the_usual_progressive_thresholds():
    assert is_progressive((-40.0, 0.0), (-5.0, 0.0))        # 35 m inside own half
    assert not is_progressive((-40.0, 0.0), (-25.0, 0.0))   # 15 m inside own half is not enough
    assert is_progressive((20.0, 0.0), (32.0, 0.0))         # 12 m in the final third is


def test_packing_weights_a_beaten_defender_above_a_beaten_forward():
    opponents = _back_four_and_midfield()
    through_midfield = progression(opponents, (-10.0, 0.0), (10.0, 0.0))
    in_behind = progression(opponents, (10.0, 0.0), (35.0, 0.0))
    per_opponent_behind = in_behind.packing_value / max(1, in_behind.bypassed)
    per_opponent_midfield = through_midfield.packing_value / max(1, through_midfield.bypassed)
    assert per_opponent_behind > per_opponent_midfield


def test_the_receiver_gets_the_same_credit_as_the_passer():
    opponents = _back_four_and_midfield()
    progress = progression(opponents, (-10.0, 0.0), (10.0, 0.0))
    assert receiving_credit(progress) == progress.packing_value


def test_a_ball_that_beats_the_defence_is_flagged():
    opponents = _back_four_and_midfield()
    assert progression(opponents, (-30.0, 0.0), (35.0, 0.0)).beat_the_last_line
    assert not progression(opponents, (-30.0, 0.0), (-25.0, 0.0)).beat_the_last_line


def test_progression_survives_an_empty_pitch():
    progress = progression([], (0.0, 0.0), (10.0, 0.0))
    assert progress.bypassed == 0 and progress.lines_broken == 0
