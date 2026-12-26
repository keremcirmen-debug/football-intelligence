# A library of formations, and predicting the ball from one

Research note for the next step. Nothing here is built yet; the point of writing it down
first is to state the one measurement that decides whether the idea is worth building.

## The idea

Collect the positions of both teams at every frame of many matches. Group the frames whose
shapes look alike. For each group, measure where the ball actually was — not as a single
point but as a distribution over the pitch. A ball that the camera loses is then answered
with a heat map: *given this shape, the ball is almost certainly in these fifteen square
metres*.

This is a different question from the one `ball_from_players.py` asks. That module picks a
player and reports his feet, which caps its accuracy at how well it can single out one of
twenty-two people. A heat map does not have to choose.

## What football already calls these things

Phases of play are not invented here. FIFA's own technical analysis of the 2022 World Cup
works with build-up (opposed and unopposed), progression, the long ball, final third,
counter-attack and attacking transition, plus set plays — corner, free kick, throw-in,
penalty — and high, mid and low block out of possession. Those names are what a coach or a
recruitment analyst already uses, so a library keyed to anything else is harder to sell than
it is to build.

Some of it is already in the data. The PFF event list labels set pieces directly; a single
match breaks down as roughly 2 085 open-play possessions, 32 throw-ins, 20 free kicks, 16
goal kicks, 8 corners, 5 kick-offs and 2 penalties. The set-piece shapes are therefore free —
they come labelled. Open play is the part that has to be grouped by shape.

SkillCorner, selling the commercial version of this, splits every physical metric by whether
the team is in or out of possession and names ten kinds of off-ball run. That split is the
useful lesson: a distance total means nothing until it is divided by phase.

## Representing a shape so that two frames can be compared

The naive approach — a 22 x 2 list of coordinates — does not compare. Substitutions,
formation changes and simple identity make two tactically identical frames look different.

The published fix is to assign **roles rather than identities** (Bialkowski et al., *Large-Scale
Analysis of Soccer Matches Using Spatiotemporal Tracking Data*, ICDM 2014): each frame's ten
outfield players are matched to ten role slots, so the shape is described by what positions
are occupied, not by who occupies them. Two frames twenty minutes apart then compare
directly, and a shape survives a substitution.

Related prior work worth knowing: StatsBomb have compressed a frame of tracking to a few
dozen numbers for exactly this kind of lookup, play2vec (KDD 2019) learns a vector per
passage of play so similar passages can be retrieved, and the patent literature around play
retrieval is largely about the same indexing problem.

## What is known about predicting the ball from players

Little, publicly. The closest published result is PathCRF (KDD 2026), which names the passer
without the ball at about 80%. Our own learned model reaches 40% on the same style of task
(see [results.md](results.md)), which is both a long way short and a useful floor: it
establishes that the information is genuinely there in the positions.

## The one thing to measure first

**Do lookalike formations really have the ball in the same place?**

Take a few thousand frames. Group them by shape. Within each group, measure how spread out
the ball positions are, and compare that spread against the spread across all frames. If
grouping by shape does not tighten the ball's distribution, the whole library is decoration
and should not be built. If it tightens it a lot, the heat map is worth building and the
grouping method is worth tuning.

This is a cheap measurement — hours, not weeks — and it comes before everything else.

## What a snapshot should store

For each kept frame: the role-assigned positions of both teams, which way each is attacking,
the phase, the set-piece label if any, the ball's position and height, the match and frame
number so it can be found again, and the side in possession. Positions normalised so the team
in possession always attacks right, because otherwise every shape appears twice.
