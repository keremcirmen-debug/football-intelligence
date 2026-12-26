from __future__ import annotations

import numpy as np

from football_intelligence.possession_rule import (
    COMPLETED,
    KEPT,
    OUT_OF_PLAY,
    TURNOVER,
    UNRESOLVED,
    ControlConfig,
    OutcomeConfig,
    SegmentConfig,
    TouchConfig,
    attribute_actor,
    ball_control_state,
    break_tie_with_future,
    break_tie_with_past,
    find_launch,
    find_receiver,
    find_strike,
    holder_at,
    last_controller,
    nearest_holder,
    off_the_pitch,
    on_the_ground,
    possession_segments,
    ray_distance,
    resolve_with_outcome,
    velocities,
)


def _player(pid: int, x: float, y: float, team: str = "left") -> dict:
    return {"player_id": pid, "pitch_x": x, "pitch_y": y, "team": team}


# --- the touch itself ------------------------------------------------------------------

def test_speed_is_metres_per_second():
    times = np.array([0.0, 0.1, 0.2])
    path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert np.allclose(velocities(times, path)[1:, 0], [10.0, 10.0])


def test_strike_is_where_the_ball_changes_direction():
    times = np.arange(0, 1.2, 0.04)
    # rolling slowly right, then struck away at speed from sample 15
    path = np.array([[i * 0.04, 0.0] if i < 15 else [15 * 0.04, (i - 15) * 0.6] for i in range(len(times))])
    assert abs(find_strike(times, path, TouchConfig(smooth_frames=1)) - 15) <= 2


def test_the_player_on_the_line_behind_the_ball_wins():
    ball = np.array([0.0, 0.0])
    direction = np.array([0.0, 10.0])  # ball leaving upfield
    behind = _player(1, 0.0, -1.6)     # on the line, slightly further away
    beside = _player(2, 1.4, 0.0)      # closer, but off to the side
    actor, reason = attribute_actor([behind, beside], ball, direction)
    assert (actor, reason) == (1, "touch")


def test_nobody_gets_a_loose_ball():
    ball = np.array([0.0, 0.0])
    far = [_player(1, 20.0, 0.0), _player(2, -25.0, 4.0)]
    assert attribute_actor(far, ball, None) == (None, "loose_ball")


def test_a_contested_ball_is_left_unanswered():
    ball = np.array([0.0, 0.0])
    pair = [_player(1, 0.5, 0.0), _player(2, -0.5, 0.0, team="right")]
    actor, reason = attribute_actor(pair, ball, None, TouchConfig(ray_weight=0.0, margin_m=0.4))
    assert (actor, reason) == (None, "contested")


def test_ray_distance_ignores_players_the_ball_is_running_towards():
    ball, direction = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    assert ray_distance(np.array([5.0, 0.0]), ball, direction) == float("inf")  # in front
    assert ray_distance(np.array([-5.0, 0.0]), ball, direction) == 0.0          # on the line behind
    assert ray_distance(np.array([-5.0, 2.0]), ball, direction) == 2.0          # behind but off to the side


def test_receiver_is_the_next_player_the_ball_reaches():
    frames = list(range(10))
    ball = np.array([[float(i), 0.0] for i in frames])
    crowd = {f: [_player(1, 0.0, 0.0), _player(2, 6.0, 0.5)] for f in frames}
    assert find_receiver(frames, ball, crowd, 0, actor=1) == (2, 5)


def test_no_receiver_when_the_ball_reaches_nobody():
    frames = list(range(10))
    ball = np.array([[float(i), 0.0] for i in frames])
    crowd = {f: [_player(1, 0.0, 0.0)] for f in frames}
    assert find_receiver(frames, ball, crowd, 0, actor=1) == (None, None)


# --- spells of possession --------------------------------------------------------------

def test_a_one_frame_flicker_does_not_become_a_spell():
    frames = list(range(9))
    holders = [1, 1, 1, 2, 1, 1, 1, 1, 1]
    segments = possession_segments(frames, holders, SegmentConfig(smooth_frames=3, min_hold_frames=2))
    assert [holder for _, _, holder in segments] == [1]


def test_a_real_change_of_possession_is_kept():
    frames = list(range(10))
    holders = [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
    segments = possession_segments(frames, holders, SegmentConfig(smooth_frames=3, min_hold_frames=2))
    assert [holder for _, _, holder in segments] == [1, 2]


def test_holder_at_falls_back_to_the_last_spell_while_the_ball_travels():
    segments = [(0, 4, 1), (5, 9, None), (10, 14, 2)]
    assert holder_at(segments, 2) == 1
    assert holder_at(segments, 7) == 1   # in flight: still the player who struck it
    assert holder_at(segments, 12) == 2


def test_nearest_holder_respects_reach():
    ball = np.array([0.0, 0.0])
    assert nearest_holder([_player(1, 0.5, 0.0), _player(2, 2.0, 0.0)], ball, reach_m=1.0) == 1
    assert nearest_holder([_player(2, 2.0, 0.0)], ball, reach_m=1.0) is None


# --- the four states -------------------------------------------------------------------

def test_ball_at_a_players_feet_is_possession():
    state, player = ball_control_state([_player(1, 0.4, 0.0)], np.array([0.0, 0.0]))
    assert (state, player) == ("possession", 1)


def test_two_opponents_on_the_ball_is_a_duel():
    pair = [_player(1, 0.4, 0.0), _player(9, -0.4, 0.0, team="right")]
    assert ball_control_state(pair, np.array([0.0, 0.0])) == ("duel", None)


def test_two_team_mates_on_the_ball_is_not_a_duel():
    pair = [_player(1, 0.3, 0.0), _player(2, -0.5, 0.0)]
    state, player = ball_control_state(pair, np.array([0.0, 0.0]))
    assert state == "possession" and player == 1


def test_a_ball_nobody_can_reach_is_loose():
    far = [_player(1, 8.0, 0.0), _player(9, -9.0, 2.0, team="right")]
    assert ball_control_state(far, np.array([0.0, 0.0])) == ("loose", None)


def test_a_pass_in_flight_still_belongs_to_the_player_who_struck_it():
    states = [("possession", 7), ("loose", None), ("loose", None), ("loose", None)]
    assert last_controller(states, 3, look_back=5) == 7
    assert last_controller(states, 3, look_back=1) is None  # too far back to see him


def test_launch_is_the_frame_the_ball_speeds_up():
    times = np.arange(0, 1.0, 0.04)
    path = np.array([[i * 0.08, 0.0] if i < 10 else [10 * 0.08 + (i - 10) * 0.8, 0.0]
                     for i in range(len(times))])
    assert find_launch(times, path) is not None


def test_no_launch_when_the_ball_just_rolls():
    times = np.arange(0, 1.0, 0.04)
    path = np.array([[i * 0.1, 0.0] for i in range(len(times))])
    assert find_launch(times, path) is None


def test_a_ball_in_the_air_belongs_to_nobody():
    assert on_the_ground(0.2)
    assert on_the_ground(None)      # no height recorded: do not throw the frame away
    assert not on_the_ground(2.4)


# --- what happened after the touch -------------------------------------------------

# the two gates below are switched off here so each test checks one thing at a time;
# they get their own tests further down
_OUT = OutcomeConfig(reach_m=1.5, hold_frames=2, max_frames=60, claim_speed_mps=0.0, depart_m=0.0)


def _straight_pass(steps: int, start=(0.0, 0.0), step=(1.0, 0.0)):
    frames = list(range(steps))
    ball = np.array([[start[0] + i * step[0], start[1] + i * step[1]] for i in range(steps)])
    return frames, ball


def test_a_pass_reaching_a_team_mate_is_completed():
    frames, ball = _straight_pass(20)
    crowd = {
        f: [_player(1, 0.0, 0.0), _player(2, float(min(f, 15)), 0.3)] for f in frames
    }
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left", config=_OUT)
    assert (out.kind, out.receiver_id) == (COMPLETED, 2)


def test_a_pass_reaching_an_opponent_is_a_turnover():
    frames, ball = _straight_pass(20)
    crowd = {
        f: [_player(1, 0.0, 0.0), _player(9, float(min(f, 15)), 0.3, team="right")] for f in frames
    }
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left", config=_OUT)
    assert (out.kind, out.receiver_id, out.team) == (TURNOVER, 9, "right")


def test_a_player_running_with_the_ball_kept_it():
    frames, ball = _straight_pass(20)
    crowd = {f: [_player(1, float(f), 0.2), _player(2, 40.0, 20.0)] for f in frames}
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left", config=_OUT)
    assert (out.kind, out.receiver_id) == (KEPT, 1)


def test_a_ball_crossing_the_line_reaches_nobody():
    frames = list(range(20))
    ball = np.array([[0.0, 30.0 + i * 1.0] for i in frames])  # running out over the touchline
    crowd = {f: [_player(1, 0.0, 30.0)] for f in frames}
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left", config=_OUT)
    assert out.kind == OUT_OF_PLAY


def test_a_ball_nobody_goes_near_is_unresolved():
    frames, ball = _straight_pass(20)
    crowd = {f: [_player(7, 40.0, 20.0)] for f in frames}
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left", config=_OUT)
    assert out.kind == UNRESOLVED


def test_a_defender_the_ball_merely_passes_by_is_not_the_receiver():
    frames, ball = _straight_pass(20)
    # a defender stands still at x=5: the ball is within reach for a single frame only
    crowd = {
        f: [_player(1, 0.0, 0.0), _player(9, 5.0, 1.2, team="right"), _player(2, float(min(f, 15)), 0.3)]
        for f in frames
    }
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left",
                               config=OutcomeConfig(reach_m=1.5, hold_frames=3, max_frames=60,
                                                    claim_speed_mps=0.0, depart_m=0.0))
    assert (out.kind, out.receiver_id) == (COMPLETED, 2)


def test_off_the_pitch_knows_the_lines():
    assert not off_the_pitch(np.array([50.0, 30.0]))
    assert off_the_pitch(np.array([54.0, 0.0]))
    assert off_the_pitch(np.array([0.0, -35.0]))


def test_a_player_pressing_the_passer_has_not_received_the_ball():
    # the ball leaves at 6 m/s; an opponent stands right next to the passer
    frames = list(range(40))
    ball = np.array([[i * 0.2, 0.0] for i in frames])
    crowd = {
        f: [_player(1, 0.0, 0.0), _player(9, 0.4, 0.4, team="right"),
            _player(2, float(min(f * 0.2, 6.0)) + 0.1, 0.2)]
        for f in frames
    }
    config = OutcomeConfig(reach_m=1.5, hold_frames=2, max_frames=40, depart_m=3.0, claim_speed_mps=0.0)
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left", config=config)
    assert (out.kind, out.receiver_id) == (COMPLETED, 2)


def test_a_ball_whistling_past_is_not_taken():
    frames = list(range(40))
    ball = np.array([[i * 0.6, 0.0] for i in frames])  # about 18 m/s
    crowd = {f: [_player(9, 6.0, 0.5, team="right")] for f in frames}
    config = OutcomeConfig(reach_m=1.5, hold_frames=2, max_frames=40, depart_m=0.0, claim_speed_mps=8.0)
    out = resolve_with_outcome(frames, ball, crowd, 0, actor=1, actor_team="left", config=config)
    assert out.kind == UNRESOLVED


# --- two players, same distance ---------------------------------------------------------

def test_two_players_at_the_same_distance_are_split_by_what_happens_next():
    frames, ball = _straight_pass(20)
    pair = [_player(1, -0.5, 0.0), _player(2, 0.5, 0.0, team="right")]
    crowd = {f: [_player(1, -0.5, 0.0), _player(2, float(f) + 0.5, 0.2, team="right")] for f in frames}
    assert break_tie_with_future(pair, frames, ball, crowd, 0, _OUT) == 2


def test_a_tie_nobody_resolves_stays_unanswered():
    # the ball stays wedged between the two of them: neither is ever alone on it
    frames, ball = _straight_pass(20, step=(0.0, 0.0))
    pair = [_player(1, -0.5, 0.0), _player(2, 0.5, 0.0, team="right")]
    crowd = {f: [_player(1, -0.5, 0.0), _player(2, 0.5, 0.0, team="right")] for f in frames}
    assert break_tie_with_future(pair, frames, ball, crowd, 0, _OUT) is None


def test_who_played_it_is_settled_by_the_frames_before():
    frames = list(range(21))
    # player 1 carries the ball in, plays it at frame 10, player 9 was merely pressing
    ball = np.array([[-5.0 + i * 0.5, 0.0] if i <= 10 else [i - 10.0, 0.0] for i in frames])
    crowd = {
        f: [_player(1, -5.0 + min(f, 10) * 0.5, 0.2), _player(9, 0.4, 1.0, team="right")]
        for f in frames
    }
    pair = [_player(1, 0.0, 0.2), _player(9, 0.4, 1.0, team="right")]
    config = OutcomeConfig(reach_m=1.5, hold_frames=2, max_frames=10, claim_speed_mps=0.0, depart_m=0.0)
    assert break_tie_with_past(pair, frames, ball, crowd, 10, config) == 1
