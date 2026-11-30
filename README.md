# Rubik's Cube Solver

A from-scratch two-phase (Kociemba-style) solver for the 3x3x3 cube, built
for make.fun's "Build the best Rubik's Cube solver, 29 November 2026"
bounty ($175 in USDC).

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

## Practice-set results

Checked locally with the kit's own checker on the practice set
(`practice/input`, pars 14–16):

| cube | par | moves | points |
|------|-----|-------|--------|
| i001 | 14 | 16 | 812.5 |
| i002 | 15 | 20 | 650.0 |
| i003 | 14 | 20 | 592.0 |
| i004 | 14 | 21 | 555.6 |
| i005 | 16 | 19 | 767.3 |
| i006 | 14 | 20 | 592.0 |
| i007 | 14 | 20 | 592.0 |
| i008 | 15 | 19 | 698.6 |
| i009 | 16 | 20 | 712.0 |
| i010 | 15 | 20 | 650.0 |
| **mean** | | **19.5** | **662.2** |

**Score: 662,198 / 1,000,000** (10/10 answered), vs about 572,000 for the
house baseline (two-phase 1.0.0, ~22 moves per cube). Two runs produce
byte-identical output. Local runtime for the whole set is about 7 seconds
(table build ~1 s, search ~6 s), well inside the 60-second budget.

## Local check

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
