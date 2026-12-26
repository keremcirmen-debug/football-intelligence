# Measured results

Every rule in this library was kept or thrown away on a number. This is the log, including
the rules that were thrown away and one claim that turned out to be wrong.

The data is PFF FC's FIFA World Cup 2022 tracking release: positions in metres at 29.97 fps,
with a separate event list naming the passer, the receiver and the outcome of every pass.
The event list is the ground truth; the rules never see it.

Matches 10503, 10504, 10505 and 10507 are used below. Settings were chosen on one match and
the figures quoted are from the others.

---

## 1 — What became of the ball after a touch

**Settings:** within 1.5 m, held for 6 frames, ball below 1 m, ball slower than 8 m/s.
**Sample:** 3 150 open-play passes across three matches.

| | Answered | Correct |
| --- | --- | --- |
| Did the pass find a team-mate? | 88% | **91%** |
| Who received it? | 90% | **79%** |

Of the 2 271 passes called complete, 2 183 really were — 96% precision. "Answered" is
reported separately on purpose: a rule that names somebody for every ball would score worse
and look better.

**What each gate was worth,** starting from 60% on the receiver question:

| Gate added | Receiver accuracy |
| --- | --- |
| Ignore frames where the ball is above 1 m | +6 points |
| Require the ball to have left the toucher's feet | +2 points |
| Ignore frames where the ball is still flying past, and hold longer | +3 points |

Using PFF's filled-in player lists instead of the visibly-tracked ones made it *worse*
(64% → 62%), so the raw list is the default.

## 2 — Who played it, when two players are equally close

**Sample:** 210 touches where two players were within the same distance of the ball.

| Rule | Correct |
| --- | --- |
| Take the nearest player | 69% |
| **Look backwards: who was alone on the ball just before** | **82%** (answered 88%) |
| Look forwards: who is alone on it just after | 30% |

This is the most useful thing the project found. The forwards rule is not merely weaker —
it is wrong by construction, because the player who ends up with the ball after a pass is
usually the passer's *opponent*. The same geometry answers two different questions depending
on which way time is searched.

## 3 — Where the ball and the lines are (match 10503)

Ball in the middle third 45% of the time; each penalty area 5–6%. Back lines stood 39–43 m
from their own goal.

## 4 — Shape and space (match 10503, one snapshot a second)

| | Width | Depth | Back line from own goal |
| --- | --- | --- | --- |
| home | 41.9 m | 39.1 m | 44.6 m |
| away | 38.8 m | 39.7 m | 39.3 m |

Median ground owned per player: 152 m². Median time for the nearest opponent to arrive:
0.9 s. As a sanity check, the two largest area-time totals in the match were the two
goalkeepers — which is exactly right, and is the kind of result that tells you the
measurement is working rather than that the goalkeepers are good.

## 5 — Phases (match 10503)

Build-up 30.0 min, settled attack 23.2, attacking transition 16.5, dead ball 4.8 — of 74.5
minutes of tracking.

The dead-ball share is far too low for a real match. The reason is the data, not the rule:
PFF's tracking covers 74.5 of roughly 100 minutes, and the missing time is mostly the
stopped time. Worth knowing before quoting any per-phase total as a share of a match.

## 6 — Finding the ball from the players alone

**Hand-written rules,** one match, median distance from the real ball:

| Rule | Median error |
| --- | --- |
| Centre of all players | 19.6 m |
| Most crowded player | 19.5 m |
| **Opponents closing in** | **15.8 m** |
| Where the players' paths meet | 19.0 m |

Right player: 12%. The signals are real but a person cannot weight them.

**The same signals handed to a model** (14 features per player, none touching the ball;
gradient-boosted trees; label = the player nearest the ball):

| Trained on | Right player | Median error | Within 5 m |
| --- | --- | --- | --- |
| 2 matches | 30.2% | 11.2 m | — |
| 4 matches | 38.7% | 7.6 m | 44% |
| **8 matches** | **40.0%** | **7.0 m** | **46%** |

Tested on 12 802 frames of two matches never trained on. Smoothing the answer over five
frames changed nothing.

Scored against PFF's own event list instead of nearest-player labels (2 162 passes, two
unseen matches): right player 28%, right team 76%, correct player in the top three 58%,
median 9.5 m.

For comparison, the published state of the art on the same kind of task (PathCRF, KDD 2026)
reports 80% for naming the passer without the ball. This library is not close, and the gap
is the honest headline.

---

## What did not work

**A pass-direction penalty.** Scoring a player by how far they sit off the line the ball
travelled along, as well as by distance, appeared to add 1.4 points. Drawing six passes
showed the touch frame was landing mid-flight, several metres from the passer. After fixing
the touch detection — the ball's slowest frame just before the speed jump — the passer sat a
median 1.81 m from the ball instead of 2.59 m, and taking the nearest player rose from 70%
to 75%. Re-measured on 1 263 corrected touches, the direction penalty gave **nothing**:
87.9% without it, 88.2% with a light penalty, 87.6% with a heavy one. The rule was deleted.

The first measurement was not wrong because the idea was bad. It was wrong because the
measurement was built on a broken timestamp, and the gain it reported was the direction rule
partly compensating for that break. Only drawing the passes found it.

**PFF's filled-in player positions.** Slightly worse than the visibly-tracked ones for every
ball-related question (see section 1).

**Equal-thirds line detection.** Splitting a team into three equal groups along the pitch put
a 4-4-2's front line 13 m up instead of 20 m. Grouping the players into bunches instead fixed
it.

**Three definitions that had to be rewritten after their first measurement:** space created
(came out negative — removing a player gives ground to *both* teams, so it is now defined as
the ground the opposition would gain), the stretch index (its test was built so that mirrored
formations made the wrong case the far one), and the dead-ball rule (a ball that has not
moved for two seconds is dead wherever it is, which broke every test whose ball was
conveniently stationary).
