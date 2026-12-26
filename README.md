# football-intelligence

[![tests](https://github.com/keremcirmen-debug/football-intelligence/actions/workflows/tests.yml/badge.svg)](https://github.com/keremcirmen-debug/football-intelligence/actions/workflows/tests.yml)

**Turning football footage into the handful of moments and measurements that decide matches.**

A ninety-minute match contains perhaps forty moments worth an analyst's attention. Finding
them means watching the whole thing. A recruitment department covering forty matches a week
cannot, so most of what happens in football is never analysed by anyone.

This project reads a match the way an analyst does — all twenty-two players at once, not just
the ball — and answers three questions a club actually asks:

- **Where should I look?** Rank every passage of play by what happened in it: a line broken,
  possession lost high up the pitch, pressure arriving fast and a player finding a way out of
  it. Out comes a list of timestamps with the reason each was chosen.
- **Was that good, or did it just work?** Score a decision against the options the player
  actually had, not against its outcome. A completed sideways pass and a missed ball that
  would have beaten four opponents are not the same event.
- **What is this player worth that no feed records?** Space owned in the final third, time on
  the ball before pressure arrives, opponents taken out of the game, whether he can turn out
  of trouble.

```bash
pip install -e ".[dev]"
python examples/demo.py      # a runnable tour, no data required
python -m pytest             # 121 tests
```

## The measurements

| Module | What it answers |
| --- | --- |
| `key_moments` | Which passages of this match should an analyst watch, and why |
| `decision_quality` | What options the player had, where his choice ranked, what he left on the pitch |
| `pressure` | How much pressure is on the ball — and how fast it is arriving |
| `progression` | Ground gained, opponents bypassed, lines broken |
| `space_metrics` | Who would reach this ground first, how long they owned it, where on the pitch |
| `possession_rule` | Who played the ball, and whether it found a team-mate or lost it |
| `team_shape` / `pitch_zones` | The shape a team is holding and where its lines are standing |
| `game_phases` | Build-up, settled attack, transition, dead ball |
| `ball_from_players` | Where the ball is, read from the shape of the whole team |

These are not invented in a vacuum. Packing — counting the opponents a pass leaves behind — is
the metric Impect built a business on. Valuing an action by what it risked as well as what it
gained is the idea behind StatsBomb's On-Ball Value. Scoring a decision against the best
available option is how the published passing and quarterback work all approach it. Where this
project follows the literature and where it departs from it is written down metric by metric
in [docs/development-notes.md](docs/development-notes.md), along with which numbers are
measured and which are constructed.

## Reading the whole team, not just the ball

The ball is the hardest thing on a football pitch to track. It is a few white pixels on a wide
shot, and it disappears on exactly the passes that matter most — the long ones. Players never
disappear.

So this project reads the players. A team's shape, how it leans, which defenders are closing
and from where: twenty-two people reacting to the ball are a better ball sensor than the ball
is. `ball_from_players` turns that into an estimate of where the ball is when nothing can see
it — **currently a median 7.0 m, with the right player named 40% of the time, on matches the
model never saw.** The published state of the art on the same task is 80%, so there is real
distance to cover, and the gap is measured rather than glossed over.

That feature matters for one reason: it is what makes everything above run on **ordinary
footage** instead of on a licensed tracking feed. Positions from video, the ball inferred from
the formation, and the whole stack of measurements on top.

## What has been measured

Against PFF FC's FIFA World Cup 2022 release, on matches the rules were not tuned on. Full
detail, including the rules that were thrown away, is in [docs/results.md](docs/results.md).

| What was measured | Result |
| --- | --- |
| Did the pass find a team-mate? (3 150 passes) | answered 88%, **91% correct**; of those called complete, 96% really were |
| Who received it? | answered 90%, **79% correct** |
| Who played it, when two players are equally close (210 contested touches) | nearest player 69%, **looking backwards 82%**, looking forwards 30% |
| Where is the ball, from the players alone (12 802 unseen frames) | **40% exact player, median 7.0 m, 46% within 5 m** |

The newer metrics — pressure ramp, decision quality, key moments — are tested for behaviour
but not yet validated against match outcomes. That is stated plainly in the development notes
rather than left for a reader to discover, and the validation order is written down.

## Three things this project is really about

**The direction you search in decides the answer.** When two players are on the ball at the
same instant, looking *backwards* finds who played it (82%) and looking *forwards* finds who
received it (30% for the same question). Same data, same distances, opposite answer.

**A rule that looks like it works usually isn't.** A pass-direction heuristic appeared to add
1.4 points of accuracy. Drawing six passes revealed the touch frame was landing mid-flight,
metres from the passer's foot. Fixing the touch detection moved the passer from a median
2.59 m to 1.81 m from the ball — and the heuristic's gain vanished entirely. It was deleted.
The [log](docs/results.md#what-did-not-work) keeps the correction rather than the claim.

**Nobody is sometimes the right answer.** A loose ball belongs to no one; a ball above head
height belongs to no one; two opponents in a duel means neither has it yet. Rules that always
name the nearest player look more complete and are less true, so these rules return `None` and
coverage is reported separately from accuracy.

## Layout

```
src/football_intelligence/   the library — plain numpy, knows nothing about file formats
tools/                       loaders and the evaluation and report scripts
examples/demo.py             a runnable tour on synthetic positions
tests/                       121 tests, each named after the thing it checks
docs/development-notes.md    every metric: its basis, its settings, what is validated
docs/results.md              what was measured, and what failed
docs/formation-library.md    the research behind the next step
```

## Running it on real data

Match data is not in this repository — it is licensed and runs to gigabytes.
`tools/pff_data.py` is the only file that knows a provider's format; point the scripts at a
folder holding `tracking/`, `events/` and `rosters/`:

```bash
python tools/key_moments_report.py --data data/pff --game 10503 --top 20
python tools/match_report.py --data data/pff --game 10503
python tools/evaluate_passes.py --data data/pff --games 10503 10504 10505
python tools/train_ball_model.py --data data/pff --games 10503 10504
```

Everything above `tools/` works on plain dictionaries — `player_id`, `pitch_x`, `pitch_y`,
`team`, optionally `vx`/`vy` — so a new provider, or positions recovered from video, needs a
loader and nothing else.

MIT licensed.
