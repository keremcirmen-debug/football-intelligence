"""Naming places on the pitch.

Every measurement worth selling is really a sentence of the form "this player did this much
of that, *here*". So the pitch needs names before the measurements can mean anything: thirds
and channels for talking to coaches, a grid of boxes for counting, and the well-known
special areas (the penalty box, the six-yard box, the space just outside the box).

Coordinates are metres with the centre spot at (0, 0), the way most tracking providers hand
them over: `x` runs along the pitch, `y` across it. A team attacking to the left is handled
by flipping the point, not by a second set of rules.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

THIRDS = ("defensive", "middle", "attacking")
CHANNELS = ("left", "left_inside", "centre", "right_inside", "right")


@dataclass(frozen=True)
class Pitch:
    length_m: float = 105.0
    width_m: float = 68.0
    penalty_depth_m: float = 16.5
    penalty_width_m: float = 40.32
    six_yard_depth_m: float = 5.5
    six_yard_width_m: float = 18.32

    @property
    def half_length(self) -> float:
        return self.length_m / 2

    @property
    def half_width(self) -> float:
        return self.width_m / 2


def facing(point, attacking_right: bool = True) -> np.ndarray:
    """The point as seen by a team attacking to the right.

    Half the pitch changes ends at the break. Rather than writing every rule twice, the
    point is turned round and the same rules apply.
    """
    spot = np.asarray(point, dtype=float).reshape(-1, 2)
    return spot if attacking_right else -spot


def inside(point, pitch: Pitch = Pitch(), margin_m: float = 0.0) -> np.ndarray:
    spot = np.asarray(point, dtype=float).reshape(-1, 2)
    return (np.abs(spot[:, 0]) <= pitch.half_length + margin_m) & (
        np.abs(spot[:, 1]) <= pitch.half_width + margin_m
    )


def third(point, attacking_right: bool = True, pitch: Pitch = Pitch()) -> list[str]:
    """Defensive, middle or attacking third, from the attacking team's point of view."""
    spot = facing(point, attacking_right)
    edge = pitch.length_m / 6  # a third of a half
    out = []
    for x in spot[:, 0]:
        if x < -edge:
            out.append(THIRDS[0])
        elif x <= edge:
            out.append(THIRDS[1])
        else:
            out.append(THIRDS[2])
    return out


def channel(point, attacking_right: bool = True, pitch: Pitch = Pitch()) -> list[str]:
    """One of the five lanes across the pitch, left to right as the attack sees it."""
    spot = facing(point, attacking_right)
    lane = pitch.width_m / 5
    out = []
    for y in spot[:, 1]:
        index = int(np.clip(np.floor((y + pitch.half_width) / lane), 0, 4))
        out.append(CHANNELS[index])
    return out


def cell(point, attacking_right: bool = True, pitch: Pitch = Pitch(),
         columns: int = 6, rows: int = 5) -> list[int]:
    """The pitch cut into `columns` x `rows` boxes, numbered from the defensive left."""
    spot = facing(point, attacking_right)
    out = []
    for x, y in spot:
        column = int(np.clip(np.floor((x + pitch.half_length) / (pitch.length_m / columns)), 0, columns - 1))
        row = int(np.clip(np.floor((y + pitch.half_width) / (pitch.width_m / rows)), 0, rows - 1))
        out.append(row * columns + column)
    return out


def in_penalty_area(point, attacking_right: bool = True, pitch: Pitch = Pitch(),
                    attacking_end: bool = True) -> np.ndarray:
    spot = facing(point, attacking_right)
    x = spot[:, 0] if attacking_end else -spot[:, 0]
    return (x >= pitch.half_length - pitch.penalty_depth_m) & (x <= pitch.half_length) & (
        np.abs(spot[:, 1]) <= pitch.penalty_width_m / 2
    )


def in_six_yard_box(point, attacking_right: bool = True, pitch: Pitch = Pitch(),
                    attacking_end: bool = True) -> np.ndarray:
    spot = facing(point, attacking_right)
    x = spot[:, 0] if attacking_end else -spot[:, 0]
    return (x >= pitch.half_length - pitch.six_yard_depth_m) & (x <= pitch.half_length) & (
        np.abs(spot[:, 1]) <= pitch.six_yard_width_m / 2
    )


def in_zone_14(point, attacking_right: bool = True, pitch: Pitch = Pitch()) -> np.ndarray:
    """The central space just outside the opponent's box — where chances are made.

    The usual definition: the pitch cut into six columns and three rows, and the central box
    of the fifth column.
    """
    spot = facing(point, attacking_right)
    column = pitch.length_m / 6
    band = pitch.width_m / 3
    x, y = spot[:, 0], spot[:, 1]
    return (x >= pitch.half_length - 2 * column) & (x < pitch.half_length - column) & (np.abs(y) <= band / 2)


def zone_name(point, attacking_right: bool = True, pitch: Pitch = Pitch()) -> list[str]:
    """A short readable name, e.g. "attacking centre" or "penalty area"."""
    spot = np.asarray(point, dtype=float).reshape(-1, 2)
    thirds = third(spot, attacking_right, pitch)
    channels = channel(spot, attacking_right, pitch)
    box = in_penalty_area(spot, attacking_right, pitch)
    own_box = in_penalty_area(spot, attacking_right, pitch, attacking_end=False)
    on = inside(spot, pitch)
    out = []
    for index in range(len(spot)):
        if not on[index]:
            out.append("off the pitch")
        elif box[index]:
            out.append("penalty area")
        elif own_box[index]:
            out.append("own penalty area")
        else:
            out.append(f"{thirds[index]} {channels[index].replace('_', ' ')}")
    return out


# --- where a team's lines are ---------------------------------------------------------

@dataclass(frozen=True)
class Lines:
    defence_m: float
    midfield_m: float
    attack_m: float

    @property
    def depth_m(self) -> float:
        return self.attack_m - self.defence_m

    @property
    def defence_to_midfield_m(self) -> float:
        return self.midfield_m - self.defence_m

    @property
    def midfield_to_attack_m(self) -> float:
        return self.attack_m - self.midfield_m


def team_lines(points, attacking_right: bool = True, keeper: bool = False) -> Lines:
    """Where the back, middle and front lines stand, read off the players themselves.

    Lines are not fixed: they slide up and down the pitch all match. The players are grouped
    along the pitch into three bunches and each bunch's average is a line, so a 4-4-2 and a
    3-5-2 are both read correctly instead of being forced into equal groups.
    """
    spot = facing(points, attacking_right)
    xs = np.sort(spot[:, 0])
    if not keeper and len(xs) > 1:
        xs = xs[1:]  # the goalkeeper is not a line
    if len(xs) < 3:
        value = float(np.mean(xs)) if len(xs) else 0.0
        return Lines(value, value, value)
    return Lines(*_three_bunches(xs))


def _three_bunches(xs: np.ndarray, rounds: int = 25) -> tuple[float, float, float]:
    """Group numbers on a line into three bunches, low to high."""
    centres = np.quantile(xs, [1 / 6, 1 / 2, 5 / 6])
    for _ in range(rounds):
        labels = np.argmin(np.abs(xs[:, None] - centres[None, :]), axis=1)
        moved = np.array([
            xs[labels == group].mean() if np.any(labels == group) else centres[group]
            for group in range(3)
        ])
        if np.allclose(moved, centres):
            break
        centres = moved
    return tuple(float(value) for value in np.sort(centres))


def space_between_lines(points, attacking_right: bool = True) -> float:
    """The gap the opponent's number ten wants to stand in, in metres."""
    lines = team_lines(points, attacking_right)
    return max(0.0, lines.defence_to_midfield_m)
