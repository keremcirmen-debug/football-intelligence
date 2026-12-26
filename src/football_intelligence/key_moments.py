"""Finding the moments in a match that are worth an analyst's attention.

Ninety minutes of footage contains perhaps forty moments that decide anything. An analyst
finds them by watching the whole match; a recruitment department watching forty matches a week
cannot. This module is the part of the project that answers *where should I look* — it reads a
match frame by frame and ranks the passages by how much actually happened in them, so the
footage can be opened at minute 63 instead of minute 1.

Importantly, it does not look for goals. Goals are already on the highlight reel. What it
scores is the stuff that decides matches and never makes a reel:

  * a line broken, or several opponents taken out by one ball;
  * possession lost or won high up the pitch;
  * pressure closing in fast — and whether the player on the ball found a way out of it;
  * the ball entering the space in front of the defence;
  * a shape coming apart: the back line and midfield pulling far enough apart to be played
    through.

Each is scored in the same unit so they can be added, and every moment keeps the reasons it
was picked, so the output is "minute 63, a ball that beat four and broke the midfield line",
not an unexplained number. An analyst who cannot see why a clip was chosen will not use the
tool twice.

No labels are needed and no event feed is required, which is the point: this runs on anything
that can be turned into positions, including a match nobody has annotated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pitch_zones import Pitch, facing, space_between_lines, third
from .pressure import Pressure, PressureConfig, carrier_pressure
from .progression import progression


@dataclass(frozen=True)
class MomentConfig:
    window_s: float = 4.0            # how much football one moment covers
    overlap_s: float = 2.0           # how far the window slides each step
    high_turnover_m: float = 15.0    # a turnover this far into the opponent's half counts as high
    # Pressure score per second that counts as closing in fast. Calibrated against the scale
    # the score actually uses: one opponent coming from 10 m to 2 m in a second and a half
    # reads as about 0.7 per second, and that is a hard press. 1.5 was the first guess and
    # nothing in a real match reached it. An opponent who covers the whole 15 m pressing
    # radius in three seconds reads as 0.5 per second, and that is already a hard press.
    fast_ramp: float = 0.5
    wide_gap_m: float = 20.0         # a gap between defence and midfield this big is playable
    top_n: int = 25


@dataclass
class Moment:
    start_s: float
    end_s: float
    score: float
    reasons: list[str] = field(default_factory=list)
    detail: dict = field(default_factory=dict)

    @property
    def minute(self) -> int:
        return int(self.start_s // 60)

    def __str__(self) -> str:
        return (f"{self.minute:02d}:{int(self.start_s % 60):02d}  "
                f"{self.score:5.1f}  {', '.join(self.reasons)}")


def _carrier(players: list[dict], ball_xy: np.ndarray) -> dict | None:
    if not len(players):
        return None
    spots = np.array([[p["pitch_x"], p["pitch_y"]] for p in players], dtype=float)
    return players[int(np.argmin(np.linalg.norm(spots - ball_xy, axis=1)))]


def score_window(
    times_s,
    ball_xy: np.ndarray,
    frames: list[list[dict]],
    attacking_right: dict[str, bool],
    config: MomentConfig = MomentConfig(),
    pitch: Pitch = Pitch(),
) -> Moment:
    """Score one passage of play. The window is assumed to be short — a few seconds."""
    times_s = np.asarray(times_s, dtype=float)
    moment = Moment(start_s=float(times_s[0]), end_s=float(times_s[-1]), score=0.0)
    if len(frames) < 2:
        return moment

    first, last = frames[0], frames[-1]
    opener, closer = _carrier(first, ball_xy[0]), _carrier(last, ball_xy[-1])
    if opener is None or closer is None:
        return moment
    team = str(opener.get("team"))
    right = attacking_right.get(team, True)

    # 1 -- what the ball did: ground, opponents bypassed, lines broken
    opponents = [(p["pitch_x"], p["pitch_y"]) for p in first if p.get("team") != team]
    progress = progression(opponents, ball_xy[0], ball_xy[-1], right, pitch)
    if progress.lines_broken:
        moment.score += 4.0 * progress.lines_broken
        moment.reasons.append(f"broke {progress.lines_broken} line(s)")
    if progress.bypassed >= 3:
        moment.score += 1.5 * progress.bypassed
        moment.reasons.append(f"beat {progress.bypassed} opponents")
    if progress.progressive:
        moment.score += 3.0
        moment.reasons.append(f"carried {progress.metres_gained:.0f} m forward")
    moment.detail["progress"] = progress

    # 2 -- did the ball change hands, and where
    if str(closer.get("team")) != team:
        where = facing([ball_xy[-1]], right)[0][0]
        high = where > config.high_turnover_m
        moment.score += 8.0 if high else 3.0
        moment.reasons.append("ball lost high up the pitch" if high else "ball lost")
        moment.detail["turnover_third"] = third([ball_xy[-1]], right)[0]

    # 3 -- pressure: how fast it arrived, and whether he got out.
    # Only measured while the same player keeps the ball: comparing the pressure on whoever
    # started the window with the pressure on whoever ended it measures two different men
    # and reads any change of possession as a press.
    opposition = [p for p in first if p.get("team") != team]
    opposition_end = [p for p in last if p.get("team") != team]
    same_man = int(opener["player_id"]) == int(closer["player_id"])
    if opposition and opposition_end and same_man:
        before = carrier_pressure(opener, opposition, right, PressureConfig())
        after = carrier_pressure(closer, opposition_end, right, PressureConfig())
        span = max(1e-6, float(times_s[-1] - times_s[0]))
        ramp = (after.score - before.score) / span
        moment.detail["pressure"] = {"from": round(before.score, 2), "to": round(after.score, 2),
                                     "per_second": round(ramp, 2)}
        if ramp >= config.fast_ramp:
            moment.score += 4.0
            moment.reasons.append(f"pressure closing fast (+{ramp:.1f}/s)")
            if progress.metres_gained > 5:
                moment.score += 5.0
                moment.reasons.append("played through it")

    # 4 -- the ball arriving between the lines
    theirs = [(p["pitch_x"], p["pitch_y"]) for p in last if p.get("team") != team]
    if len(theirs) >= 8:
        gap = space_between_lines(theirs, attacking_right=not right)
        moment.detail["gap_between_their_lines_m"] = round(gap, 1)
        if gap >= config.wide_gap_m:
            moment.score += 2.5
            moment.reasons.append(f"{gap:.0f} m gap in front of their defence")

    moment.score = round(moment.score, 1)
    return moment


def find_moments(
    times_s,
    ball_xy,
    frames: list[list[dict]],
    attacking_right: dict[str, bool],
    config: MomentConfig = MomentConfig(),
    pitch: Pitch = Pitch(),
) -> list[Moment]:
    """Slide a window over the whole match and return the passages worth watching, best first.

    Windows overlap, so one long passage of play can produce several entries. They are not
    merged on purpose: a build-up, the ball breaking a line, and the turnover that follows are
    three things an analyst may want separately.
    """
    times_s = np.asarray(times_s, dtype=float)
    ball_xy = np.asarray(ball_xy, dtype=float).reshape(-1, 2)
    if len(times_s) < 2:
        return []

    out: list[Moment] = []
    start = 0
    while start < len(times_s) - 1:
        finish = int(np.searchsorted(times_s, times_s[start] + config.window_s))
        finish = min(finish, len(times_s) - 1)
        if finish <= start:
            break
        moment = score_window(times_s[start: finish + 1], ball_xy[start: finish + 1],
                              frames[start: finish + 1], attacking_right, config, pitch)
        if moment.score > 0:
            out.append(moment)
        step = int(np.searchsorted(times_s, times_s[start] + config.overlap_s)) - start
        start += max(1, step)
    out.sort(key=lambda item: -item.score)
    return out[: config.top_n]


def as_clips(moments: list[Moment], lead_s: float = 3.0, tail_s: float = 2.0) -> list[dict]:
    """Turn the moments into clip boundaries, in seconds, ready to cut footage with.

    An analyst needs the run-up to a moment as much as the moment: a line broken makes no
    sense without the three seconds of build-up that opened it.
    """
    return [
        {
            "from_s": round(max(0.0, moment.start_s - lead_s), 1),
            "to_s": round(moment.end_s + tail_s, 1),
            "minute": moment.minute,
            "score": moment.score,
            "why": "; ".join(moment.reasons),
        }
        for moment in moments
    ]
