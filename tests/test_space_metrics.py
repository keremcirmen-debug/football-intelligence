from __future__ import annotations

import numpy as np

from football_intelligence.pitch_zones import Pitch
from football_intelligence.space_metrics import (
    SpaceConfig,
    area_time,
    control_areas,
    find_runs,
    pressure_on_everyone,
    space_created,
    team_control,
    time_to_pressure,
)

PITCH = Pitch()
FINE = SpaceConfig(grid_m=2.0)


def _player(pid: int, x: float, y: float, team: str = "left", vx: float = 0.0, vy: float = 0.0) -> dict:
    return {"player_id": pid, "pitch_x": x, "pitch_y": y, "team": team, "vx": vx, "vy": vy}


def test_two_players_split_the_pitch_in_half():
    areas = control_areas([_player(1, -20.0, 0.0), _player(2, 20.0, 0.0, "right")], PITCH, FINE)
    assert abs(areas[1] - areas[2]) < 200          # roughly equal
    assert abs(sum(areas.values()) - PITCH.length_m * PITCH.width_m) < 400


def test_a_lone_player_owns_everything():
    areas = control_areas([_player(1, 0.0, 0.0)], PITCH, FINE)
    assert abs(areas[1] - PITCH.length_m * PITCH.width_m) < 400


def test_a_crowded_player_owns_less_than_a_free_one():
    crowd = [_player(1, 0.0, 0.0)] + [_player(i + 2, 3.0 * np.cos(i), 3.0 * np.sin(i), "right") for i in range(4)]
    crowded = control_areas(crowd, PITCH, FINE)[1]
    free = control_areas([_player(1, 0.0, 0.0)] + [_player(9, 45.0, 30.0, "right")], PITCH, FINE)[1]
    assert free > crowded


def test_running_at_the_space_wins_it():
    still = control_areas([_player(1, 0.0, 0.0), _player(2, 6.0, 0.0, "right")], PITCH,
                          SpaceConfig(grid_m=2.0, reaction_s=0.0))
    moving = control_areas([_player(1, 0.0, 0.0, vx=7.0), _player(2, 6.0, 0.0, "right")], PITCH,
                           SpaceConfig(grid_m=2.0, reaction_s=0.7))
    assert moving[1] > still[1]


def test_the_team_totals_add_up_to_the_pitch():
    players = [_player(i, -30.0 + 6.0 * i, 0.0, "left" if i < 5 else "right") for i in range(10)]
    totals = team_control(players, PITCH, FINE)
    assert abs(sum(totals.values()) - PITCH.length_m * PITCH.width_m) < 400


def test_area_time_is_area_multiplied_by_seconds():
    frame = [_player(1, 0.0, 0.0)]
    totals = area_time([frame, frame, frame], [0.0, 1.0, 2.0], PITCH, FINE)
    area = control_areas(frame, PITCH, FINE)[1]
    assert abs(totals[1] - 3 * area) < 1.0


def test_pressure_arrives_sooner_from_close_by():
    player = _player(1, 0.0, 0.0)
    near = time_to_pressure(player, [_player(9, 5.0, 0.0, "right")])
    far = time_to_pressure(player, [_player(9, 25.0, 0.0, "right")])
    assert near < far
    assert time_to_pressure(player, []) == float("inf")


def test_everyone_gets_a_pressure_time():
    players = [_player(1, 0.0, 0.0), _player(9, 4.0, 0.0, "right")]
    times = pressure_on_everyone(players)
    assert set(times) == {1, 9}
    assert all(value > 0 for value in times.values())


def test_a_player_takes_ground_away_from_the_other_team():
    players = [_player(1, 0.0, 0.0), _player(2, -30.0, 0.0), _player(9, 10.0, 0.0, "right")]
    assert space_created(players, 1, PITCH, FINE) > 0.0
    assert space_created(players, 404, PITCH, FINE) == 0.0


def test_a_walk_is_not_a_run():
    times = np.arange(0, 3.0, 0.1)
    walk = np.stack([times * 1.5, np.zeros_like(times)], axis=1)
    assert find_runs(times, walk) == []


def test_a_sprint_upfield_is_a_forward_run():
    times = np.arange(0, 3.0, 0.1)
    path = np.stack([times * 7.0, np.zeros_like(times)], axis=1)
    runs = find_runs(times, path)
    assert len(runs) == 1
    assert runs[0].kind == "forward"
    assert runs[0].distance_m > 15


def test_sprinting_back_is_a_recovery_run_and_across_is_sideways():
    times = np.arange(0, 3.0, 0.1)
    back = np.stack([-times * 7.0, np.zeros_like(times)], axis=1)
    across = np.stack([np.zeros_like(times), times * 7.0], axis=1)
    assert find_runs(times, back)[0].kind == "recovery"
    assert find_runs(times, across)[0].kind == "sideways"


def test_direction_of_play_turns_the_run_round():
    times = np.arange(0, 3.0, 0.1)
    path = np.stack([times * 7.0, np.zeros_like(times)], axis=1)
    assert find_runs(times, path, attacking_right=False)[0].kind == "recovery"
