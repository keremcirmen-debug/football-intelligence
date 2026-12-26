# football-intelligence

[![tests](https://github.com/keremcirmen-debug/football-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/keremcirmen-debug/football-intelligence/actions/workflows/tests.yml)

Reading a football match from tracking data: who played the ball, what became of it, who
owns which part of the pitch, which moment of the match this is — and where the ball is when
nobody can see it.

Tracking data gives you twenty-three dots at thirty frames a second. Everything a scout
actually wants to know — *was he free, was he pressed, did he find his man, what was the
shape around him* — has to be reconstructed from those dots. This library is that
reconstruction, written one question at a time, with every rule measured against a
provider's own labels before it was kept.

```bash
pip install -e ".[dev]"
python examples/demo.py      # a runnable tour, no data required
python -m pytest             # 76 tests
```

## What it does

| Module | The question it answers |
| --- | --- |
| `possession_rule` | Who played the ball, and did the pass find a team-mate or lose it? |
| `pitch_zones` | Where did it happen — thirds, channels, the box, zone 14, and where a team's lines are standing |
| `team_shape` | How wide, how deep, how compact is this team right now? |
| `space_metrics` | Who would reach this ground first, how long did they own it, how fast is pressure arriving? |
| `game_phases` | Build-up, settled attack, transition, or dead ball? |
| `ball_features` / `ball_from_players` | Where is the ball, inferred from the players alone? |

## Measured results

Against PFF FC's FIFA World Cup 2022 release, on matches the rules were not tuned on. Full
detail, including what failed, is in [docs/results.md](docs/results.md).

| What was measured | Result |
| --- | --- |
| Did the pass find a team-mate? (3 150 passes) | answered 88% of them, **91% correct**; of the passes called complete, 96% really were |
| Who received it? | answered 90%, **79% correct** |
| Who played it, when two players are equally close (210 contested touches) | nearest player 69%, **looking backwards 82%**, looking forwards 30% |
| Where is the ball, from the players alone (12 802 unseen frames) | **40% exact player, median 7.0 m, 46% within 5 m** |

That last row is the open problem. The published state of the art on the same kind of task
(PathCRF, KDD 2026) reaches 80% — so there is a long way
to go, and knowing by how much is the point of measuring it.

## Three things this project is really about

**The direction you search in decides the answer.** When two players are on the ball at the
same instant, looking *backwards* finds who played it (82%) and looking *forwards* finds who
received it. Searching the wrong way round gives 30% — worse than guessing between two
players. Same data, same distance, opposite answer.

**A rule that looks like it works usually isn't.** A pass-direction penalty appeared to add
1.4 points of accuracy. Drawing six passes revealed why: the touch frame was landing
mid-flight, several metres from the passer's foot. Fixing the touch detection — take the
ball's slowest frame just before its speed jumps — moved the passer from a median 2.59 m to
1.81 m from the ball, and the direction rule's gain vanished entirely. It was deleted. The
[log](docs/results.md#what-did-not-work) keeps the correction rather than the claim.

**Nobody is sometimes the right answer.** A loose ball belongs to no one; a ball above head
height belongs to no one; two opponents in a duel means neither has it yet. Rules that always
name the nearest player look more complete and are less true, so these rules are allowed to
return `None` and the measurements report coverage separately from accuracy.

## Layout

```
src/football_intelligence/   the library — plain numpy, no data format knowledge
tools/                       the loader and the evaluation scripts for PFF data
examples/demo.py             a runnable tour on synthetic positions
tests/                       76 tests, each named after the thing it checks
docs/                        measured results and the formation-library research note
```

## The data

Not in this repository. The measurements come from PFF FC's FIFA World Cup 2022 tracking
release (licensed by PFF FC, available on request, several gigabytes). `tools/pff_data.py` is the only
file that knows its format; point the evaluation scripts at a folder holding `tracking/`,
`events/` and `rosters/`:

```bash
python tools/evaluate_passes.py --data data/pff --games 10503 10504 10505
python tools/match_report.py --data data/pff --game 10503
python tools/train_ball_model.py --data data/pff --games 10503 10504 --out models/ball_holder.joblib
python tools/evaluate_ball_model.py --data data/pff --games 10505 10507
```

Everything above `tools/` works on plain dictionaries — `player_id`, `pitch_x`, `pitch_y`,
`team`, and optionally `vx`/`vy` — so another provider needs a new loader and nothing else.

## Where it is going

The next step is a library of formations: collect the positions of both teams at every
frame, group the ones that look alike, and measure where the ball actually was in each
group. A ball that cannot be seen is then predicted as a heat map over the pitch rather than
as a single chosen player. The research behind that is written up in
[docs/formation-library.md](docs/formation-library.md); the first thing to measure is stated
there, and it has not been measured yet.

MIT licensed.
