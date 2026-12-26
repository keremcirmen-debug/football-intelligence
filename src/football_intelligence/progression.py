"""Progression: how far forward the ball went, and how many opponents it left behind.

Distance travelled is not progress. A thirty-metre pass across the back line moves the ball a
long way and beats nobody; a six-metre pass between two midfielders can take four opponents
out of the game. The metric that caught this first is **packing** — count the opponents the
ball has left behind it — and it is now standard enough that a club analyst will recognise
the number on sight.

Three things are measured here, in rising order of how much football they know:

  * **ground gained** towards the goal, with the usual thresholds for calling a pass
    progressive;
  * **opponents bypassed** — Impect's definition: opponents left further from their own goal
    than the ball is, after the action. The variant that counts only the five closest to goal
    is the one that separates a pass through midfield from a pass that beats the defence;
  * **lines broken** — which of the opponent's three bunches the ball went through, read off
    the opponents themselves rather than from a formation written on a team sheet.

The line weighting (a defender counts more than a midfielder, who counts more than a forward)
follows the public description of Impect's scoring. The exact weights are not published and
the ones here are a stated choice, not a reproduction.

Everything works from positions only, so it applies to a pass PFF labelled, a carry nobody
labelled, and a sequence reconstructed from video alike.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pitch_zones import Pitch, facing, team_lines

# how much removing a player from the game is worth, by the line he was standing in.
# Public write-ups of Impect's score describe defender 3 / midfielder 2 / forward 1;
# the real weights are not published, so these are a stated choice.
LINE_WEIGHTS = {"defence": 3.0, "midfield": 2.0, "attack": 1.0}


@dataclass(frozen=True)
class Progress:
    metres_gained: float          # towards the goal being attacked
    share_of_remaining: float     # fraction of the distance to goal that was eaten up
    bypassed: int                 # opponents left behind
    bypassed_defenders: int       # of those, how many were among the five closest to goal
    lines_broken: int             # 0, 1, 2 or 3
    packing_value: float          # bypassed opponents, weighted by the line they stood in
    progressive: bool

    @property
    def beat_the_last_line(self) -> bool:
        return self.lines_broken >= 3


def player_lines(points, attacking_right: bool = True, keeper: bool = False) -> list[str]:
    """Label each player as defence, midfield or attack, by where he is standing.

    `attacking_right` is the direction *these* players attack. Getting it wrong turns a back
    four into a front four, so when labelling the opposition, pass the opposite of the ball
    team's direction.

    Read off the players, not off a formation: a 4-4-2 that has dropped its midfield onto its
    defence has two lines that frame, whatever the team sheet says.
    """
    spot = facing(points, attacking_right)
    if not len(spot):
        return []
    lines = team_lines(spot, attacking_right=True, keeper=keeper)
    edges = [(lines.defence_m + lines.midfield_m) / 2, (lines.midfield_m + lines.attack_m) / 2]
    out = []
    for x in spot[:, 0]:
        if x <= edges[0]:
            out.append("defence")
        elif x <= edges[1]:
            out.append("midfield")
        else:
            out.append("attack")
    return out


def _goal_distance(spot: np.ndarray, pitch: Pitch) -> np.ndarray:
    """Distance to the goal being attacked, for points already turned to face right."""
    goal = np.array([pitch.half_length, 0.0])
    return np.linalg.norm(np.atleast_2d(spot) - goal, axis=1)


def bypassed_opponents(
    opponents,
    start,
    end,
    attacking_right: bool = True,
    pitch: Pitch = Pitch(),
) -> tuple[list[int], list[int]]:
    """Which opponents the ball left behind, and which of those were last-line defenders.

    Impect's definition: an opponent is bypassed when, after the action, he is further from
    his own goal than the ball. Only opponents the ball actually went past count — somebody
    already behind the ball was never in the game to be taken out of it.

    Returns (indexes bypassed, indexes bypassed who were among the five closest to goal).
    """
    others = facing(opponents, attacking_right)
    if not len(others):
        return [], []
    from_spot = facing([start], attacking_right)[0]
    to_spot = facing([end], attacking_right)[0]

    to_goal = _goal_distance(others, pitch)
    before = float(_goal_distance(from_spot, pitch)[0])
    after = float(_goal_distance(to_spot, pitch)[0])

    # bypassed: the ball is now closer to goal than he is, and was not before
    passed = np.flatnonzero((to_goal > after) & (to_goal <= before))
    last_line = set(np.argsort(to_goal)[:5].tolist())
    return passed.tolist(), [index for index in passed.tolist() if index in last_line]


def lines_broken(
    opponents,
    start,
    end,
    attacking_right: bool = True,
) -> int:
    """How many of the opponent's three lines the ball went through.

    Worked out in the defending team's own frame, where their goalkeeper is the deepest man
    and their back line is the one in front of him. Read from the attacking team's side the
    same players look like a front line, and the count comes out of the wrong end.
    """
    if len(np.asarray(opponents, dtype=float).reshape(-1, 2)) < 3:
        return 0
    theirs = facing(opponents, not attacking_right)
    lines = team_lines(theirs, attacking_right=True, keeper=False)
    from_x = float(facing([start], not attacking_right)[0][0])
    to_x = float(facing([end], not attacking_right)[0][0])
    if to_x >= from_x:
        return 0  # the ball went away from their goal: nothing was broken
    heights = [lines.attack_m, lines.midfield_m, lines.defence_m]
    return int(sum(1 for height in heights if to_x <= height < from_x))


def is_progressive(start, end, attacking_right: bool = True, pitch: Pitch = Pitch()) -> bool:
    """The common definition: a pass is progressive if it eats enough of the way to goal.

    Thresholds vary by provider. The widely used rule is 30 m of progress inside a team's own
    half, 15 m across the halfway line, and 10 m inside the opponent's half, which is what is
    used here. Stated so that anybody comparing our numbers with a provider's knows why they
    differ.
    """
    from_spot = facing([start], attacking_right)[0]
    to_spot = facing([end], attacking_right)[0]
    gained = float(_goal_distance(from_spot, pitch)[0] - _goal_distance(to_spot, pitch)[0])
    own_half = from_spot[0] < 0
    other_half = to_spot[0] > 0
    if own_half and not other_half:
        return gained >= 30.0
    if own_half and other_half:
        return gained >= 15.0
    return gained >= 10.0


def progression(
    opponents,
    start,
    end,
    attacking_right: bool = True,
    pitch: Pitch = Pitch(),
    weights: dict[str, float] | None = None,
) -> Progress:
    """Every progression measure for one pass or carry, in one pass over the positions."""
    weights = weights or LINE_WEIGHTS
    from_spot = facing([start], attacking_right)[0]
    to_spot = facing([end], attacking_right)[0]
    before = float(_goal_distance(from_spot, pitch)[0])
    after = float(_goal_distance(to_spot, pitch)[0])

    passed, defenders = bypassed_opponents(opponents, start, end, attacking_right, pitch)
    labels = player_lines(opponents, attacking_right=not attacking_right)
    value = sum(weights.get(labels[index], 1.0) for index in passed) if labels else float(len(passed))

    return Progress(
        metres_gained=round(before - after, 2),
        share_of_remaining=round((before - after) / before, 3) if before > 1e-6 else 0.0,
        bypassed=len(passed),
        bypassed_defenders=len(defenders),
        lines_broken=lines_broken(opponents, start, end, attacking_right),
        packing_value=round(value, 1),
        progressive=is_progressive(start, end, attacking_right, pitch),
    )


def receiving_credit(progress: Progress) -> float:
    """The receiver is credited with the same bypassed opponents as the passer.

    Impect do this deliberately: getting on the end of a pass that beats four opponents is a
    skill of its own — it is the run that made the pass available. Crediting only the passer
    makes every forward look like a passenger.
    """
    return progress.packing_value
