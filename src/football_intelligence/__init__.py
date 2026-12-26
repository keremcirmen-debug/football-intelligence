"""Football analytics from tracking data: possession, space, phases, and a ball-free ball.

The package is deliberately small and flat. Each module answers one question:

  * `possession_rule`  — who played the ball, and what became of it;
  * `pitch_zones`      — where on the pitch something happened;
  * `team_shape`       — the shape a team is holding;
  * `space_metrics`    — who owns which ground, for how long, and how fast it closes;
  * `game_phases`      — which moment of the match this is;
  * `ball_features`    — what a player looks like to a model that cannot see the ball;
  * `ball_from_players`— where the ball is, inferred from the players alone.
"""

__all__ = [
    "ball_features",
    "ball_from_players",
    "game_phases",
    "pitch_zones",
    "possession_rule",
    "space_metrics",
    "team_shape",
]
