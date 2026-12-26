# Development notes

What each metric is, where it comes from in the literature or in industry practice, how this
implementation differs, and — most importantly — which numbers are trustworthy and which are
constructed. Anyone who picks this project up should be able to tell those two apart without
reading the code.

Conventions used throughout: positions in metres, centre spot at (0, 0), `x` along the pitch,
`y` across it. Every function takes the attacking direction explicitly rather than assuming
one. A player is a dictionary with `player_id`, `pitch_x`, `pitch_y`, `team`, and optionally
`vx`/`vy`.

---

## 1. Why these metrics and not others

The brief was to measure what actually decides matches, not what is easy to count. Three
filters were applied to every candidate:

1. **Does the industry pay for it?** Metrics that appear in CIES Football Observatory
   profiles, Impect's product, StatsBomb's OBV, or SkillCorner's physical splits are metrics
   a club already knows how to read. A new metric has to be explained before it can be used;
   a known one only has to be computed.
2. **Can it be computed from positions alone?** Everything here must survive on tracking data
   with no event feed, because the long-term target is footage nobody has annotated.
3. **Is it checkable?** A metric that cannot be wrong is not a measurement.

What was deliberately *not* built, and why: expected goals and possession-value models (they
need shot and goal outcomes over many matches — a labelling problem, not a geometry problem);
physical loads such as high-speed running distance (already standard, already well served, and
dependent on tracking quality rather than on any insight); and anything requiring body pose
(no tracking provider supplies torso angle, and recovering it from video is its own project).

### What the industry measures, in brief

- **CIES Football Observatory** build position-adjusted indices on a 0–100 scale across eight
  areas of play, weighting the areas that matter for each position, and normalise for minutes
  played and the standard of the competition. The lesson taken from them is not the formula
  but the discipline: a raw per-90 number is meaningless until it is adjusted for position,
  minutes and level of opposition.
- **Impect** built their business on *packing* — counting the opponents a pass or carry leaves
  behind, with a separate count for the five closest to goal. Implemented here in
  `progression.py`.
- **StatsBomb/Hudl's On-Ball Value** scores every action by how it moves the team's
  probability of scoring and conceding, and crucially penalises a loss by the value the team
  had already built. The idea taken from it is that an action must be judged by what it
  risked as well as what it gained.
- **Expected threat** values moving the ball into dangerous areas rather than only shots.
- **PPDA, field tilt, progressive passes** are the common team-level pressing and progression
  measures; useful, and all of them are shares or counts that this library's primitives
  produce as a by-product.

Sources are listed at the bottom.

---

## 2. Progression — `progression.py`

**Bypassed opponents (packing).** An opponent is bypassed when, after the action, he is
further from his own goal than the ball is, and he was not already behind it. `bypassed_defenders`
restricts that to the five opponents closest to their goal, which is what separates a pass
through midfield from a pass that beats the defence.

**Line weighting.** Public descriptions of Impect's score weight a beaten defender above a
beaten midfielder above a beaten forward. The weights used here are 3 / 2 / 1 and are a
*stated choice*: the real weights are not published. They live in `LINE_WEIGHTS` and are a
one-line change.

**Lines broken.** The opponent's three lines are clustered from the opponents' own positions,
not read off a formation. Worked out in the defending team's frame, which matters: read from
the attacking side, a back four looks like a front line and the count comes out of the wrong
end. That bug existed and the tests caught it.

**Progressive.** The common 30 m / 15 m / 10 m thresholds (own half, across the halfway line,
opponent half). Providers differ; ours is written down so a discrepancy can be explained.

**Status:** trustworthy. This is counting, and the counting rule is the published one.

## 3. Pressure — `pressure.py`

Two definitions, both kept because they disagree usefully:

- **Arrival time** — how long the quickest opponent needs to reach the carrier, under a
  movement model. This is the definition used in the recent tracking-data pressure work and it
  is a physical quantity.
- **Spatial score** — every opponent within 15 m, weighted by a distance falloff and weighted
  up if he is on the goal side. This is the Bundesliga pressing-study style of definition. It
  notices what arrival time cannot: three opponents at eight metres is not the same situation
  as one.

**The ramp is ours.** Published work samples pressure over the last ten seconds of a defensive
sequence and reports that it rises towards the end, especially in successful presses. Nobody
publishes a rate-of-change metric at the moment of a touch. `ramp_into` gives the change per
second over the window leading into a decision, and it is the number that distinguishes a
player who saw it coming from one who was caught. The ramp is only measured while the same
player keeps the ball — comparing the pressure on whoever started a window with the pressure
on whoever ended it measures two different men and reads every turnover as a press.

**Movement model.** Time to reach a point is `reaction_s + distance from the drifted position
/ top speed`. The reaction term has to be added back on: without it a player sprinting at a
target two metres away "arrives" in 0.03 s, and the model concludes nobody can ever be
pressed. That bug existed too.

**Status:** arrival time is trustworthy. The spatial score and the ramp are constructed — the
falloff exponent, the 15 m radius, the goal-side bonus and the 0.5-per-second "fast" threshold
are all choices stated in `PressureConfig` and `MomentConfig`. They are internally consistent
and have not been validated against anything, because football has no ground truth for "how
pressed was he". Any comparison between players using these is comparing them on our ruler.

## 4. Decision quality — `decision_quality.py`

The counterfactual design, which is what every serious treatment of this problem uses: value
**every option the player had**, then score the choice against the best of them.

- `pass_options` builds one option per reachable team-mate, each with a completion estimate,
  what the pass would be worth, and how much time the receiver would have on it.
- `decision_score` reports the chosen pass's rank among those options and the **gap** — the
  value left on the pitch. Rank alone is misleading: second best of fifteen with a gap of 0.3
  is a good decision.
- `receiving_orientation` labels a reception open / half-turned / closed, and `turned_forward`
  catches the single most valuable thing a midfielder does under pressure.

**Two honest limits.**

*Completion is geometry, not a model.* It asks whether an opponent can reach the passing lane
before the ball does, with a quarter-second reading delay, and turns the tightest margin on
the lane into a probability through a logistic curve whose steepness is a stated choice. The
shape is roughly: clear lane 0.85, squeezed between two opponents 0.5, played straight at
somebody 0.2. **This is not calibrated against real completion rates, and calibrating it
against labelled passes is the single highest-value next job in the project.** Until then,
treat the number as an ordering of options, not as a probability.

*Value is progression, not goals.* Options are scored in metres gained, opponents bypassed and
time the receiver would have, combined with weights in `DecisionConfig`. The published
frameworks use expected goals or possession value. Ours is a weaker ruler and a checkable one;
swapping in a possession-value model later changes one function, `worth_of`.

*Orientation uses direction of travel, not body shape.* Tracking data has no torso angle and
velocity is the accepted fallback. It is wrong for a player standing still or side-stepping,
so anybody slower than walking pace is reported as half-turned rather than guessed at. The
60°/120° thresholds come from published work on reading body shape from footage and are that
author's choice, not a league standard.

**Status:** the structure is sound and matches the literature. The numbers are provisional.

## 5. Space — `space_metrics.py`

Ownership by who reaches ground first, not by who is nearest. `area_time` is square metres
owned multiplied by the seconds they were owned; `area_time_by_zone` splits that by third,
which is what turns it from a curiosity into a recruitment number — a centre-back owns
enormous uncontested space in front of his own goal, while 40 m² in the final third is a far
harder thing to own.

`space_created` had to be redefined after its first measurement came out negative: removing a
player gives his ground to *both* teams, so it is now the ground the opposition would gain
without him, which cannot be negative.

**Status:** the geometry is trustworthy; the grid resolution (2 m) and top speed (7 m/s) are
stated settings. Sanity check that it is working: the two largest area-time totals in a match
are the goalkeepers.

## 6. Key moments — `key_moments.py`

The part that answers *where should I look*. A window slides over the match and scores each
passage on lines broken, opponents bypassed, ground gained, possession changing hands and how
high up, pressure arriving fast and whether the player played through it, and the ball
arriving in the gap in front of the defence.

Deliberately **not** goal detection — goals are already on the highlight reel. And every moment
carries the reasons it was picked, because an analyst who cannot see why a clip was chosen
will not use the tool twice.

**Status:** constructed throughout. The weights (4 points per line broken, 8 for a high
turnover, and so on) are an editorial judgement about what deserves attention, not a
measurement. They are all in one place and are meant to be argued with.

## 7. Possession and the rest

`possession_rule.py`, `pitch_zones.py`, `team_shape.py`, `game_phases.py` and the ball-free
work are measured against PFF's own event labels; see [results.md](results.md) for the
numbers, including the rules that were thrown away.

---

## Roadmap, in the order the work should be done

1. **Calibrate the pass-completion estimate** against labelled passes. Everything in decision
   quality inherits its error, and the fix is a day's work with data already in hand.
2. **Run decision quality across full matches** and check the obvious thing: do the players
   everyone agrees are good decision-makers come out with smaller gaps? If they do not, either
   the metric or the consensus is wrong, and finding out which is the whole point.
3. **Validate the pressure ramp** against something external — turnovers, for instance. If
   fast-ramp moments really do precede losses more often, the ramp is measuring something.
4. **Replace progression-based option value with a possession-value model** once enough
   labelled outcomes are available. One function changes.
5. **Position and minutes adjustment**, in the CIES manner, before any number is quoted as a
   player's rating rather than as a match observation.
6. **The formation library** ([formation-library.md](formation-library.md)) — group lookalike
   shapes, measure where the ball actually was in each group, and answer the ball's position
   as a distribution over the pitch instead of as a chosen player.

## Sources

- [CIES Football Observatory performance glossary](https://football-observatory.com/IMG/pdf/perf_glossary_en.pdf) and [prospect-sheet glossary](https://football-observatory.com/IMG/pdf/ps_glossary_en.pdf) — position-adjusted indices across eight areas of play, and the minutes/level weighting.
- [Impect's packing definitions, as summarised publicly](https://www.goaliqai.com/packing-rate-line-breaking-passes-explained/) and [a working analyst's account of packing](https://www.huddlebreakdown.com/p/why-packing-matters) — bypassed opponents, bypassed defenders, and credit to the receiver.
- [On-Ball Value (StatsBomb / Hudl)](https://www.hudl.com/blog/statsbomb-on-ball-value) — valuing actions by the change in scoring and conceding probability, and penalising losses by the value already built.
- [The keys of pressing to gain the ball (Forcher et al., Bundesliga tracking study)](https://pure.rug.nl/ws/files/1055451766/The_keys_of_pressing_to_gain_the_ball_Characteristics_of_defensive_pressure_in_elite_soccer_using_tracking_data.pdf) — spatial pressure definitions and the ten-second pressure profile.
- [Quantifying defensive pressure on the ball carrier based on minimum arrival time](https://arxiv.org/pdf/2606.09452) — the arrival-time definition of pressure.
- [Evaluating passing decision-making: receiver selection (MPNN)](https://arxiv.org/html/2605.25696v1) — scoring how often a player picks the top-ranked option.
- [A risk-reward assessment of passing decisions](https://www.researchgate.net/publication/352783371_A_risk-reward_assessment_of_passing_decisions_comparison_between_positional_roles_using_tracking_data_from_professional_men's_soccer) — comparing the chosen pass against safer alternatives.
- [Evaluating quarterback decision making through tracking data](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=12032&context=etd) — separating execution from decision, and the best-available-option baseline.
- [A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions (Fernández et al.)](https://arxiv.org/pdf/2011.09426) — possession value, and pass values by line broken.
- [Through the Gaps: uncovering tactical line-breaking passes with clustering](https://arxiv.org/pdf/2506.06666) — line-breaking passes and how packing is used as a benchmark.
- [Always look on the bright side of the field: estimating player orientation](https://arxiv.org/pdf/2003.00943) — body orientation from video, and velocity as the practical fallback.
- [Half-Turn](https://github.com/HyzenTech/half-turn) — the open/half-turned/closed thresholds used here.
- [Large-scale analysis of soccer matches using spatiotemporal tracking data (Bialkowski et al., ICDM 2014)](https://ieeexplore.ieee.org/document/7023383) — role assignment rather than player identity, used by the formation-library plan.
