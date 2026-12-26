"""The shape a team holds, read off the eleven dots.

None of this needs the ball, which is the point: these are the measurements that can be
produced on every frame of every match. A team that defends narrow and shallow is a
different team from one that defends wide and deep, and that difference is visible in the
positions alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pitch_zones import Lines, facing, team_lines


@dataclass(frozen=True)
class Shape:
    width_m: float          # how far the widest two players are apart across the pitch
    depth_m: float          # and along it
    spread_m: float         # average distance from the team's centre: one number for compactness
    area_m2: float          # the ground the team's outline covers
    centre_x_m: float
    centre_y_m: float
    lines: Lines

    @property
    def back_line_m(self) -> float:
        return self.lines.defence_m


def _outfield(points, attacking_right: bool, keeper: bool) -> np.ndarray:
    spot = facing(points, attacking_right)
    if keeper or len(spot) < 2:
        return spot
    return spot[np.argsort(spot[:, 0])][1:]  # the goalkeeper stands apart and distorts everything


def convex_area_m2(points) -> float:
    """The area of the outline drawn around the players."""
    spot = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(spot) < 3:
        return 0.0
    order = np.lexsort((spot[:, 1], spot[:, 0]))
    spot = spot[order]

    def half(rows: np.ndarray) -> list:
        stack: list = []
        for point in rows:
            while len(stack) >= 2:
                first, second = stack[-2], stack[-1]
                cross = (second[0] - first[0]) * (point[1] - first[1]) - (second[1] - first[1]) * (point[0] - first[0])
                if cross > 0:
                    break
                stack.pop()
            stack.append(point)
        return stack

    hull = half(spot)[:-1] + half(spot[::-1])[:-1]
    if len(hull) < 3:
        return 0.0
    ring = np.array(hull, dtype=float)
    x, y = ring[:, 0], ring[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def team_shape(points, attacking_right: bool = True, keeper: bool = False) -> Shape:
    spot = _outfield(points, attacking_right, keeper)
    if not len(spot):
        return Shape(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Lines(0.0, 0.0, 0.0))
    centre = spot.mean(axis=0)
    return Shape(
        width_m=float(spot[:, 1].max() - spot[:, 1].min()),
        depth_m=float(spot[:, 0].max() - spot[:, 0].min()),
        spread_m=float(np.mean(np.linalg.norm(spot - centre, axis=1))),
        area_m2=convex_area_m2(spot),
        centre_x_m=float(centre[0]),
        centre_y_m=float(centre[1]),
        lines=team_lines(spot, attacking_right=True, keeper=True),
    )


def shape_series(frames: list, attacking_right: bool = True) -> list[Shape]:
    """`frames` is a list of position lists, one per frame."""
    return [team_shape(points, attacking_right) for points in frames]


def stretch_index(home, away, attacking_right: bool = True) -> float:
    """How far apart the two teams' centres are: high when the game is stretched end to end."""
    first, second = team_shape(home, attacking_right), team_shape(away, attacking_right)
    return float(np.hypot(first.centre_x_m - second.centre_x_m, first.centre_y_m - second.centre_y_m))
