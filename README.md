# Rubik's Cube Solver

[![make.fun · rubiks-cube-solver-01-run-20261129](https://make.fun/badge/rubiks-cube-solver-01-run-20261129.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/bangfadli121-arch/rubiks-cube-solver-01-entry/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261129/bangfadli121-arch/rubiks-cube-solver-01-entry/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261129)

A from-scratch two-phase (Kociemba-style) solver for the 3x3x3 cube, built
for [make.fun's "Build the best Rubik's Cube solver, 29 November 2026"
bounty](https://make.fun/bounty/rubiks-cube-solver-01-run-20261129) ($175 in USDC).

One program answers a whole set of 10 scrambled cubes in a single run:

```sh
node main.ts
```

It reads `MAKEFUN_INPUT_DIR` (default `/input`)/`<id>/cube.txt` — a 54-letter
facelet string in Kociemba order (faces U, R, F, D, L, B) — and writes
`MAKEFUN_OUTPUT_DIR` (default `/output`)/`<id>/solution.txt` with the solving
moves separated by spaces, in the half-turn metric. It needs Node 22, no
dependencies, no network, no clock reads and no randomness: the search is
cut off by node count only, so two executions write byte-identical output.

## Algorithm

The cube is kept as a cubie model (corner/edge permutation + orientation).
The search is Herbert Kociemba's two-phase algorithm, implemented here from
the algorithm's description:

- **Phase 1** reaches the subgroup G1 (all corners and edges oriented, the
  UD-slice edges inside the slice) using any of the 18 face moves.
- **Phase 2** solves inside G1 using only U/D quarter turns and R/L/F/B half
  turns, which keep the cube inside G1.

Both phases are iterative-deepening depth-first searches guided by pruning
tables that are generated at runtime by breadth-first search, so the
repository ships no lookup tables at all:

- Phase 1: twist x flip (2187 x 2048), slice x flip (495 x 2048),
  slice x twist (495 x 2187).
- Phase 2: joint tables (slice permutation x corner permutation) and
  (slice permutation x edge permutation), 24 x 40320 each — a joint distance
  is exact for fixing both coordinates at once, so it prunes far better
  than the separate tables' maximum.

The outer loop raises the phase-1 depth limit from its lower bound, and at
every G1 state reached it finds that state's shortest phase-2 solution,
keeping the best total. Move-order pruning skips a repeated face and, of two
commuting opposite faces, only the order with the smaller face number.

To squeeze further, the solver runs diversified bonus passes over different
search trees and keeps the shortest solution per cube:
- Pass 2 solves the inverse cube with a reversed move order (20M nodes).
- Pass 3 solves the cube under a 90-degree whole-cube rotation about the
  x-axis (the old FB axis becomes UD, so the search uses a different G1
  subgroup; 20M nodes, only when the best so far is >= 19 moves). This found
  a 15-move solution for i004 (was 20) and 17 for i005 (was 18); moves are
  mapped back through the rotation. Pass 1 itself was trimmed to 50M nodes
  to make room — it loses nothing on the practice set.
- Pass 4 is a deep inverse pass (50M nodes, level cap 40M) — the same tree
  as pass 2 but 2.5x the budget. The 16-move solution for i006 only appears
  past 45M nodes (45M finds 19, 50M finds 16), so a shallow inverse pass
  can never see it. It runs only for cubes that resisted everything (best
  >= 19 after pass 3 and pass 1 found >= 20 moves), and at most 50M deep
  nodes in total across the set (one cube only — a second deep pass measured
  55.5 s but a repeat run hit 58+ s on a slow VM slice, so it is not worth
  the timeout risk). All passes together
  fit the 60-second budget; everything is still cut off by node count only,
  so the output stays deterministic.

## Practice-set results

Checked locally with the kit's own checker on the practice set
(`practice/input`, pars 14–16):

| cube | par | moves | points |
|------|-----|-------|--------|
| i001 | 14 | 16 | 812.5 |
| i002 | 15 | 17 | 822.8 |
| i003 | 14 | 18 | 684.0 |
| i004 | 14 | 15 | 896.9 |
| i005 | 16 | 17 | 908.7 |
| i006 | 14 | 16 | 812.5 |
| i007 | 14 | 20 | 592.0 |
| i008 | 15 | 19 | 698.6 |
| i009 | 16 | 19 | 767.3 |
| i010 | 15 | 17 | 822.8 |
| **mean** | | **17.4** | **781.8** |

**Score: 781,809 / 1,000,000** (10/10 answered), vs about 572,000 for the
house baseline (two-phase 1.0.0, ~22 moves per cube). Two runs produce
byte-identical output. Local runtime for the whole set is about 53 seconds
(table build ~1 s, search ~52 s), inside the 60-second budget.

## Local check

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
