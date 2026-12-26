from __future__ import annotations

import numpy as np

from football_intelligence.pitch_zones import (
    Pitch,
    cell,
    channel,
    in_penalty_area,
    in_six_yard_box,
    in_zone_14,
    inside,
    space_between_lines,
    team_lines,
    third,
    zone_name,
)

PITCH = Pitch()


def test_known_spots_land_in_the_right_third():
    spots = [(0.0, 0.0), (-40.0, 0.0), (40.0, 0.0)]
    assert third(spots) == ["middle", "defensive", "attacking"]


def test_attacking_the_other_way_turns_the_thirds_round():
    assert third([(40.0, 0.0)], attacking_right=False) == ["defensive"]
    assert third([(-40.0, 0.0)], attacking_right=False) == ["attacking"]


def test_the_five_channels_run_left_to_right():
    ys = [-30.0, -15.0, 0.0, 15.0, 30.0]
    assert channel([(0.0, y) for y in ys]) == ["left", "left_inside", "centre", "right_inside", "right"]


def test_channels_mirror_when_the_attack_turns_round():
    assert channel([(0.0, -30.0)], attacking_right=False) == ["right"]


def test_the_penalty_spot_is_in_the_penalty_area():
    spot = [(PITCH.half_length - 11.0, 0.0)]
    assert in_penalty_area(spot)[0]
    assert not in_six_yard_box(spot)[0]
    assert in_six_yard_box([(PITCH.half_length - 3.0, 0.0)])[0]


def test_the_corner_flag_is_on_the_pitch_and_the_stand_is_not():
    assert inside([(PITCH.half_length, PITCH.half_width)])[0]
    assert not inside([(PITCH.half_length + 3.0, 0.0)])[0]
    assert not inside([(0.0, -PITCH.half_width - 2.0)])[0]


def test_zone_14_is_the_middle_just_outside_the_box():
    assert in_zone_14([(30.0, 0.0)])[0]           # central, outside the box
    assert not in_zone_14([(30.0, 25.0)])[0]      # wide
    assert not in_zone_14([(0.0, 0.0)])[0]        # halfway line


def test_the_grid_has_one_number_per_box():
    corners = [(-52.0, -33.0), (52.0, 33.0)]
    assert cell(corners) == [0, 29]


def test_a_point_off_the_pitch_is_named_as_such():
    assert zone_name([(70.0, 0.0)]) == ["off the pitch"]
    assert zone_name([(0.0, 0.0)]) == ["middle centre"]
    assert zone_name([(45.0, 0.0)]) == ["penalty area"]


def test_lines_are_read_off_the_players():
    # keeper, four defenders on -20, four midfielders on 0, two forwards 20 upfield
    xs = [-50.0] + [-20.0] * 4 + [0.0] * 4 + [20.0] * 2
    lines = team_lines([(x, 0.0) for x in xs])
    assert round(lines.defence_m) == -20
    assert round(lines.attack_m) == 20
    assert round(lines.depth_m) == 40


def test_a_team_pushed_up_has_a_higher_back_line():
    low = team_lines([(x, 0.0) for x in [-50.0] + [-35.0] * 4 + [-15.0] * 4 + [5.0] * 2])
    high = team_lines([(x, 0.0) for x in [-30.0] + [-10.0] * 4 + [10.0] * 4 + [30.0] * 2])
    assert high.defence_m > low.defence_m


def test_the_gap_between_defence_and_midfield_is_measured():
    tight = [(x, 0.0) for x in [-50.0] + [-20.0] * 4 + [-14.0] * 4 + [-8.0] * 2]
    stretched = [(x, 0.0) for x in [-50.0] + [-20.0] * 4 + [0.0] * 4 + [20.0] * 2]
    assert space_between_lines(stretched) > space_between_lines(tight)


def test_lines_survive_a_short_list():
    assert team_lines([(0.0, 0.0), (5.0, 0.0)]).defence_m == 5.0
    assert np.isfinite(team_lines([]).defence_m)
