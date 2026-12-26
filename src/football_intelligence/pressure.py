"""Pressure on the player with the ball — how much of it, and how fast it arrived.

Two separate ideas, and mixing them up is the usual mistake:

  * **How much** pressure there is right now. Two definitions are in use and both are kept
    here, because they disagree in useful ways. The *arrival-time* definition asks how long
    the quickest opponent needs to reach the carrier (Umemoto/Fujii and others, 2026); the
    *spatial* definition adds up every nearby opponent with a weight that falls off with
    distance and counts opponents on the goal side more heavily (the Bundesliga pressing
    study of Forcher and colleagues, 2022). The first is a clean physical number; the second
    notices that three opponents at eight metres is a different situation from one.

  * **How fast** it is arriving. This is the part nobody publishes. A carrier at 1.2 s of
    pressure who was at 1.3 s a second ago is comfortable; one who was at 3.0 s a second ago
    is about to be swallowed. The same instant reads identically on any snapshot metric. The
    `ramp` functions here measure the rate of change, and `ramp_into` reports the build-up
    over the window leading into a touch, which is the number a decision should be judged
    against.

The published work samples pressure over the last ten seconds of a defensive sequence and
finds it rises towards the end, especially when the press wins the ball. That is the same
quantity, measured over a sequence rather than at a touch.

Nothing here is validated against a label — football has no ground truth for "how pressed
was he". The arrival-time number is physical and trustworthy; the spatial score and the ramp
are *constructed* quantities whose weights are stated in the config and nowhere else.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .space_metrics import SpaceConfig, time_to_reach


@dataclass(frozen=True)
class PressureConfig:
    radius_m: float = 15.0       # beyond this an opponent is not pressing, whatever else is true
    falloff: float = 1.5         # how sharply the weight drops with distance; >1 means close opponents dominate
    goal_side_bonus: float = 0.5 # extra weight for an opponent between the carrier and the goal he attacks
    reaction_s: float = 0.7      # a running opponent keeps going for this long before he can turn
    top_speed_mps: float = 7.0


@dataclass(frozen=True)
class Pressure:
    seconds_to_arrival: float   # the quickest opponent's time to reach the carrier
    count: int                  # opponents inside the radius
    score: float                # the weighted spatial sum: 1.0 is roughly one opponent at touching distance

    @property
    def is_pressed(self) -> bool:
        """Under 1.5 s is the threshold used throughout; it is a choice, not a finding."""
        return self.seconds_to_arrival <= 1.5


def _space_config(config: PressureConfig) -> SpaceConfig:
    return SpaceConfig(top_speed_mps=config.top_speed_mps, reaction_s=config.reaction_s)


def carrier_pressure(
    carrier: dict,
    opponents: list[dict],
    attacking_right: bool = True,
    config: PressureConfig = PressureConfig(),
) -> Pressure:
    """Pressure on one player, by both definitions at once."""
    if not opponents:
        return Pressure(float("inf"), 0, 0.0)
    spot = np.array([carrier["pitch_x"], carrier["pitch_y"]], dtype=float)
    arrival = float(np.min(time_to_reach(opponents, spot[None, :], _space_config(config))))

    others = np.array([[p["pitch_x"], p["pitch_y"]] for p in opponents], dtype=float)
    distance = np.linalg.norm(others - spot, axis=1)
    inside = distance <= config.radius_m
    if not inside.any():
        return Pressure(arrival, 0, 0.0)

    weight = (1.0 - distance[inside] / config.radius_m) ** config.falloff
    ahead = (others[inside][:, 0] - spot[0]) * (1 if attacking_right else -1) > 0
    weight = weight * (1.0 + config.goal_side_bonus * ahead)
    return Pressure(arrival, int(inside.sum()), float(weight.sum()))


def pressure_series(
    frames: list[list[dict]],
    carrier_ids: list[int | None],
    attacking_right: bool = True,
    config: PressureConfig = PressureConfig(),
) -> list[Pressure | None]:
    """Pressure on whoever has the ball, frame by frame. `None` where nobody has it."""
    out: list[Pressure | None] = []
    for people, carrier_id in zip(frames, carrier_ids):
        carrier = next((p for p in people if int(p["player_id"]) == carrier_id), None)
        if carrier is None:
            out.append(None)
            continue
        opponents = [p for p in people if p.get("team") != carrier.get("team")]
        out.append(carrier_pressure(carrier, opponents, attacking_right, config))
    return out


def _values(series: list[Pressure | None], field: str) -> np.ndarray:
    return np.array([
        getattr(item, field) if item is not None else np.nan for item in series
    ], dtype=float)


def pressure_ramp(times_s, series: list[Pressure | None], field: str = "score") -> np.ndarray:
    """Rate of change of pressure, per second. Positive means pressure is closing in.

    On the arrival-time field the sign flips meaning: arrival time *falling* is pressure
    rising, so that series is negated before differencing. The number then always reads the
    same way — bigger is more pressure arriving faster.
    """
    times_s = np.asarray(times_s, dtype=float)
    values = _values(series, field)
    if field == "seconds_to_arrival":
        values = -np.where(np.isfinite(values), values, np.nan)
    if len(values) < 2:
        return np.zeros(len(values))
    steps = np.diff(times_s)
    steps[steps <= 0] = np.nan
    rate = np.diff(values) / steps
    return np.concatenate([rate[:1], rate])


def ramp_into(
    times_s,
    series: list[Pressure | None],
    index: int,
    window_s: float = 2.0,
    field: str = "score",
) -> dict[str, float]:
    """How pressure built over the window leading into one moment.

    This is the number to put next to a decision. A pass played under 1.0 s of pressure that
    was 3.0 s two seconds earlier was played by somebody who saw it coming; the same pass
    with a flat ramp was played in comfort. Judging the two the same way is the thing this
    avoids.

    Returns the value at the start and end of the window, the change, and the change per
    second. All are NaN where the window has no readings.
    """
    times_s = np.asarray(times_s, dtype=float)
    values = _values(series, field)
    if field == "seconds_to_arrival":
        values = -np.where(np.isfinite(values), values, np.nan)
    start = int(np.searchsorted(times_s, times_s[index] - window_s))
    piece = values[start: index + 1]
    span = float(times_s[index] - times_s[start])
    if not len(piece) or np.all(np.isnan(piece)) or span <= 0:
        return {"from": float("nan"), "to": float("nan"),
                "change": float("nan"), "per_second": float("nan")}
    first = float(piece[np.flatnonzero(~np.isnan(piece))[0]])
    last = float(piece[np.flatnonzero(~np.isnan(piece))[-1]])
    return {"from": first, "to": last, "change": last - first, "per_second": (last - first) / span}


def pressure_profile(
    times_s,
    series: list[Pressure | None],
    end_index: int,
    seconds: float = 10.0,
    buckets: int = 10,
    field: str = "score",
) -> list[float]:
    """Pressure over the last `seconds` of a sequence, in equal buckets.

    The shape of this curve is what the pressing literature reports on: in sequences where
    the press wins the ball, it rises towards the end. One number per bucket, so sequences of
    different lengths can be averaged together.
    """
    times_s = np.asarray(times_s, dtype=float)
    values = _values(series, field)
    if field == "seconds_to_arrival":
        values = -np.where(np.isfinite(values), values, np.nan)
    finish = times_s[end_index]
    edges = np.linspace(finish - seconds, finish, buckets + 1)
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        keep = (times_s >= low) & (times_s <= high)
        piece = values[keep]
        piece = piece[~np.isnan(piece)]
        out.append(float(piece.mean()) if len(piece) else float("nan"))
    return out
