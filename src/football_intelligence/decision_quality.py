"""Decision quality: not what he did, but what he could have done instead.

Completion rate says a player passed well. It cannot say he passed *wisely*. A midfielder who
turns away from pressure and plays a safe ball sideways completes 95% of his passes and does
nothing; the one who spots the pass that beats three opponents and misplays it reads as
worse. Every serious treatment of this problem answers it the same way — estimate the value of
**every option the player had at the moment he played it**, then score the choice against the
best of them. That counterfactual design is what the NFL quarterback work, the risk-reward
passing studies and the recent receiver-selection models all share.

So this module builds, for one frame:

  * the options — every team-mate he could have played, each with how likely the ball was to
    get there and how much it would have been worth;
  * the choice — where the pass he actually played ranks among them;
  * the gap — the value he left on the pitch.

Two honest limits, stated here rather than buried:

**The completion estimate is geometry, not a trained model.** It asks whether an opponent can
reach the passing lane before the ball does. A learned pass-completion model built on labelled
passes would be better and is the obvious next step; what is here is transparent and needs no
labels, which is what makes it usable on footage nobody has annotated.

**Value is progression, not goals.** The published frameworks score options in expected goals
or possession value. This one scores them in ground gained and opponents bypassed, because
those can be computed from positions alone. It is a weaker ruler, and it is the right ruler to
start with: it is checkable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pitch_zones import Pitch
from .progression import Progress, progression
from .space_metrics import SpaceConfig, time_to_reach


@dataclass(frozen=True)
class DecisionConfig:
    ball_speed_mps: float = 15.0     # a firm ground pass
    lane_samples: int = 12           # how finely the passing lane is checked
    lane_start: float = 0.15         # ignore the first stretch: the passer's own feet
    lane_end: float = 0.90           # and the last: the receiver is standing there to take it
    defender_delay_s: float = 0.25   # an opponent has to read the pass before he can move for it
    steepness: float = 2.5           # how sharply the estimate swings around a dead heat
    max_pass_m: float = 50.0
    top_speed_mps: float = 7.0
    reaction_s: float = 0.4
    packing_weight: float = 2.5      # metres of progress one bypassed opponent is treated as worth
    pressure_relief_weight: float = 3.0  # metres of progress one second of freedom is treated as worth


@dataclass(frozen=True)
class Option:
    receiver_id: int
    target: tuple[float, float]
    completion: float        # 0 to 1, from lane geometry
    progress: Progress
    value: float             # completion x what it would be worth
    pressure_after_s: float  # how long the receiver would have on the ball


def _lane_completion(
    start: np.ndarray,
    end: np.ndarray,
    opponents: list[dict],
    config: DecisionConfig,
) -> float:
    """How likely the ball is to survive the lane, from arrival times along it.

    Walk along the line from passer to receiver. At each point, compare how long the ball
    takes to get there with how long the quickest opponent takes. The tightest margin on the
    whole lane decides the pass.
    """
    if not opponents:
        return 1.0
    steps = np.linspace(config.lane_start, config.lane_end, config.lane_samples)
    lane = start + (end - start)[None, :] * steps[:, None]
    ball_time = np.linalg.norm(lane - start, axis=1) / max(1e-6, config.ball_speed_mps)
    theirs = time_to_reach(opponents, lane,
                           SpaceConfig(top_speed_mps=config.top_speed_mps,
                                       reaction_s=config.reaction_s)) + config.defender_delay_s
    margin = float(np.min(theirs - ball_time[None, :]))
    # A dead heat is a coin flip; the curve either side of it is a stated shape, not a fitted
    # one. Roughly: a clear lane with the nearest opponent eight metres off reads around 0.85,
    # a pass squeezed between two opponents around 0.5, a pass played straight at somebody
    # around 0.2. Calibrating this against labelled passes is the obvious next job.
    return float(1.0 / (1.0 + np.exp(-margin * config.steepness)))


def worth_of(progress: Progress, pressure_after_s: float, config: DecisionConfig) -> float:
    """What a pass would be worth if it arrived, in metres-of-progress equivalent.

    Three things, added: the ground gained, the opponents taken out of the game, and how much
    time the receiver would have when it got there. The third matters because a pass that
    arrives into a crowd has given the ball away in slow motion.
    """
    free = min(pressure_after_s, 3.0) if np.isfinite(pressure_after_s) else 3.0
    return (
        progress.metres_gained
        + config.packing_weight * progress.packing_value
        + config.pressure_relief_weight * free
    )


def pass_options(
    players: list[dict],
    carrier_id: int,
    attacking_right: bool = True,
    pitch: Pitch = Pitch(),
    config: DecisionConfig = DecisionConfig(),
) -> list[Option]:
    """Every pass available to the carrier, scored. Best first."""
    carrier = next((p for p in players if int(p["player_id"]) == carrier_id), None)
    if carrier is None:
        return []
    team = carrier.get("team")
    mates = [p for p in players if p.get("team") == team and int(p["player_id"]) != carrier_id]
    opponents = [p for p in players if p.get("team") != team]
    start = np.array([carrier["pitch_x"], carrier["pitch_y"]], dtype=float)
    their_spots = [(p["pitch_x"], p["pitch_y"]) for p in opponents]

    out: list[Option] = []
    for mate in mates:
        end = np.array([mate["pitch_x"], mate["pitch_y"]], dtype=float)
        if float(np.linalg.norm(end - start)) > config.max_pass_m:
            continue
        completion = _lane_completion(start, end, opponents, config)
        progress = progression(their_spots, start, end, attacking_right, pitch)
        after = float(np.min(time_to_reach(
            opponents, end[None, :],
            SpaceConfig(top_speed_mps=config.top_speed_mps, reaction_s=config.reaction_s),
        ))) if opponents else float("inf")
        out.append(Option(
            receiver_id=int(mate["player_id"]),
            target=(float(end[0]), float(end[1])),
            completion=round(completion, 3),
            progress=progress,
            value=round(completion * worth_of(progress, after, config), 2),
            pressure_after_s=round(after, 2),
        ))
    return sorted(out, key=lambda option: -option.value)


def best_option(options: list[Option]) -> Option | None:
    return options[0] if options else None


def decision_score(options: list[Option], chosen_id: int | None) -> dict:
    """Where the pass he played ranks among the passes he had.

    `gap` is the headline: the value left on the pitch, in metres-of-progress equivalent.
    Zero means he found the best ball available. It is reported alongside the rank because
    second-best out of fifteen with a gap of 0.3 is a good decision, and the rank alone would
    call it a miss.
    """
    if not options:
        return {"options": 0, "chosen_rank": None, "chosen_value": None,
                "best_value": None, "gap": None, "picked_best": None}
    best = options[0]
    chosen = next((option for option in options if option.receiver_id == chosen_id), None)
    if chosen is None:
        return {"options": len(options), "chosen_rank": None, "chosen_value": None,
                "best_value": best.value, "gap": None, "picked_best": False}
    rank = options.index(chosen) + 1
    return {
        "options": len(options),
        "chosen_rank": rank,
        "chosen_value": chosen.value,
        "best_value": best.value,
        "gap": round(best.value - chosen.value, 2),
        "picked_best": rank == 1,
    }


def safest_and_boldest(options: list[Option]) -> tuple[Option | None, Option | None]:
    """The least and most risky options on offer — the two ends of what he was choosing between."""
    if not options:
        return None, None
    return (max(options, key=lambda o: o.completion),
            max(options, key=lambda o: o.progress.packing_value))


# --- which way he was facing when it arrived -------------------------------------------

OPEN, HALF_TURNED, CLOSED = "open", "half_turned", "closed"


def receiving_orientation(
    player: dict,
    attacking_right: bool = True,
    open_deg: float = 60.0,
    closed_deg: float = 120.0,
) -> str:
    """Open, half-turned or closed, from the angle between his run and the goal he attacks.

    A player who receives already facing forward can play the next ball immediately; one
    facing his own goal has to turn first, and that turn is what pressing is designed to
    punish. The thresholds — under 60 degrees open, 60 to 120 half-turned, over 120 closed —
    come from published work on reading body shape from footage, and they are that author's
    choice rather than a league standard.

    **This uses direction of travel, not body shape.** Tracking data has no torso angle, and
    velocity is the accepted fallback. It is wrong for a player standing still or side-
    stepping, so a player slower than walking pace is reported as half-turned rather than
    guessed at.
    """
    speed = np.array([player.get("vx", 0.0), player.get("vy", 0.0)], dtype=float)
    if float(np.linalg.norm(speed)) < 1.0:
        return HALF_TURNED
    goal = np.array([1.0 if attacking_right else -1.0, 0.0])
    cosine = float(speed @ goal / np.linalg.norm(speed))
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    if angle < open_deg:
        return OPEN
    if angle <= closed_deg:
        return HALF_TURNED
    return CLOSED


def turned_forward(before: dict, after: dict, attacking_right: bool = True) -> bool:
    """Did he take the ball facing his own goal and turn out of it?

    The single most valuable thing a midfielder does under pressure, and one of the few that
    no event feed records.
    """
    return (
        receiving_orientation(before, attacking_right) == CLOSED
        and receiving_orientation(after, attacking_right) == OPEN
    )
