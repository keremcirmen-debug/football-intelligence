"""Reading the PFF FIFA World Cup 2022 release.

The release is three files per match: tracking frames (bz2-compressed JSON lines), an event
list, and a roster. Nothing else in this project knows the file format — everything above
this module works on plain dictionaries with `player_id`, `pitch_x`, `pitch_y`, `team`.

Coordinates arrive in metres with the centre spot at (0, 0), which is what the library
expects, so no conversion is needed.

The data itself is not in this repository. It is licensed by PFF FC and runs to several
gigabytes; see the README for how to request it.
"""
from __future__ import annotations

import bz2
import json
from pathlib import Path
from typing import Iterator


def load_roster(path: str | Path) -> dict[int, dict]:
    """player_id -> {"team": "home"/"away", "shirt": int, "name": str, "position": str}."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[int, dict] = {}
    for row in rows:
        player = row.get("player") or {}
        team = (row.get("team") or {}).get("name")
        out[int(player.get("id", row.get("playerId", -1)))] = {
            "team": team,
            "shirt": row.get("shirtNumber"),
            "name": player.get("nickname") or player.get("name"),
            "position": row.get("positionGroupType"),
        }
    return out


def players_of(frame: dict, roster: dict[int, dict], smoothed: bool = False) -> list[dict]:
    """The players visible in one frame, as the library's plain dictionaries.

    PFF ships two lists: the players actually seen, and a filled-in version where missing
    players are guessed. The filled-in list measured slightly worse for finding the ball, so
    the visible list is the default.
    """
    suffix = "PlayersSmoothed" if smoothed else "Players"
    out: list[dict] = []
    for side in ("home", "away"):
        for row in frame.get(side + suffix) or []:
            player_id = row.get("playerId")
            if player_id is None or row.get("x") is None:
                continue
            out.append({
                "player_id": int(player_id),
                "pitch_x": float(row["x"]),
                "pitch_y": float(row["y"]),
                "team": side,
                "shirt": row.get("jerseyNum"),
                "position": roster.get(int(player_id), {}).get("position"),
            })
    return out


def ball_of(frame: dict) -> tuple[float, float, float] | None:
    balls = frame.get("balls") or []
    if not balls or balls[0].get("x") is None:
        return None
    ball = balls[0]
    return float(ball["x"]), float(ball["y"]), float(ball.get("z") or 0.0)


def read_frames(path: str | Path) -> Iterator[dict]:
    """Every tracking frame of a match, one at a time — the files are too large to hold."""
    with bz2.open(Path(path), "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def add_speeds(frames: list[list[dict]], fps: float = 29.97) -> list[list[dict]]:
    """Fill in `vx`/`vy` for each player by comparing consecutive frames.

    Several measurements need to know who is moving and which way — space ownership, runs,
    and every feature about closing down the ball. PFF gives positions only.
    """
    previous: dict[int, tuple[float, float]] = {}
    out: list[list[dict]] = []
    for players in frames:
        row = []
        for player in players:
            spot = (player["pitch_x"], player["pitch_y"])
            was = previous.get(player["player_id"])
            moved = player.copy()
            if was is not None:
                moved["vx"] = (spot[0] - was[0]) * fps
                moved["vy"] = (spot[1] - was[1]) * fps
            else:
                moved["vx"] = moved["vy"] = 0.0
            previous[player["player_id"]] = spot
            row.append(moved)
        out.append(row)
    return out


def load_events(path: str | Path) -> list[dict]:
    """The event list, flattened to the fields this project uses."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("gameEvents", raw) if isinstance(raw, dict) else raw
    out = []
    for row in rows:
        for event in row.get("possessionEvents") or [row]:
            out.append({
                "frame": row.get("startFrame") or event.get("gameEventStartFrame"),
                "kind": event.get("possessionEventType"),
                "passer": event.get("passerPlayerId"),
                "receiver": event.get("receiverPlayerId"),
                "outcome": event.get("passOutcomeType"),
                "setpiece": row.get("setpieceType"),
                "game_event": row.get("gameEventType"),
            })
    return [row for row in out if row["frame"] is not None]


def passes(events: list[dict]) -> list[dict]:
    """Open-play passes with both ends named: the rows the evaluations are scored against."""
    return [
        row for row in events
        if row["kind"] in {"PA", "CR"} and row["passer"] and row["setpiece"] in (None, "O")
    ]
