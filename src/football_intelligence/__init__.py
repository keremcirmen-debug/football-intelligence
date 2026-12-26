"""Match analysis from tracking data: what happened, where, under how much pressure, and how good the decision was.

The package is deliberately small and flat. Each module answers one question:

  * `possession_rule`  — who played the ball, and what became of it;
  * `pitch_zones`      — where on the pitch something happened;
  * `team_shape`       — the shape a team is holding;
  * `space_metrics`    — who owns which ground, for how long, and how fast it closes;
  * `game_phases`      — which moment of the match this is;
  * `progression`      — ground gained, opponents bypassed, lines broken;
  * `pressure`         — how much pressure is on the ball, and how fast it is arriving;
  * `decision_quality` — the options a player had, and where his choice ranked among them;
  * `key_moments`      — which passages of a match are worth an analyst's time;
  * `ball_features`    — what a player looks like to a model that cannot see the ball;
  * `ball_from_players`— where the ball is, inferred from the whole team's shape.
"""

__all__ = [
    "ball_features",
    "ball_from_players",
    "decision_quality",
    "game_phases",
    "key_moments",
    "pitch_zones",
    "possession_rule",
    "pressure",
    "progression",
    "space_metrics",
    "team_shape",
]
