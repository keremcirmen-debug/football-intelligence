from __future__ import annotations

from football_intelligence.team_shape import convex_area_m2, stretch_index, team_shape


def _four_four_two(back: float, width: float) -> list[tuple[float, float]]:
    keeper = [(back - 15.0, 0.0)]
    defence = [(back, y) for y in (-width / 2, -width / 6, width / 6, width / 2)]
    middle = [(back + 15.0, y) for y in (-width / 2, -width / 6, width / 6, width / 2)]
    front = [(back + 30.0, y) for y in (-width / 6, width / 6)]
    return keeper + defence + middle + front


def test_a_wide_team_is_wider_than_a_narrow_one():
    narrow = team_shape(_four_four_two(-20.0, 20.0))
    wide = team_shape(_four_four_two(-20.0, 50.0))
    assert wide.width_m > narrow.width_m
    assert wide.spread_m > narrow.spread_m


def test_a_team_pushed_up_has_a_higher_back_line_but_the_same_depth():
    low = team_shape(_four_four_two(-35.0, 40.0))
    high = team_shape(_four_four_two(-5.0, 40.0))
    assert high.back_line_m > low.back_line_m
    assert round(high.depth_m) == round(low.depth_m)


def test_the_goalkeeper_is_left_out_of_the_shape():
    shape = team_shape(_four_four_two(-20.0, 40.0))
    assert round(shape.depth_m) == 30  # back line to front line, not keeper to front line


def test_area_of_a_square_is_its_side_squared():
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert round(convex_area_m2(square)) == 100
    assert convex_area_m2([(0.0, 0.0), (1.0, 1.0)]) == 0.0


def test_a_compact_team_covers_less_ground():
    tight = team_shape(_four_four_two(-20.0, 25.0))
    loose = team_shape(_four_four_two(-20.0, 55.0))
    assert loose.area_m2 > tight.area_m2


def test_the_game_is_stretched_when_the_two_centres_are_far_apart():
    home = _four_four_two(-35.0, 40.0)                                  # sitting deep
    away_far = [(-x, y) for x, y in _four_four_two(-35.0, 40.0)]        # the other side, also deep
    away_close = [(-x, y) for x, y in _four_four_two(5.0, 40.0)]        # pushed up onto them
    assert stretch_index(home, away_far) > stretch_index(home, away_close)


def test_an_empty_team_does_not_crash():
    shape = team_shape([])
    assert shape.width_m == 0.0 and shape.area_m2 == 0.0
