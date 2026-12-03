# Nonogram Solver

A deterministic nonogram solver for the make.fun bounty
`nonogram-solver-01-run-20261202` (Build the best nonogram solver,
2 December 2026).

## How it works

`main.ts` (Node 22, no dependencies) reads every instance under
`/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`:

- **Exact line solving.** Each row and column is solved with a
  forward/backward dynamic program over its block placements: a cell is
  fixed only when every placement consistent with the clues agrees on it.
  Propagation runs to a fixed point, re-solving only lines touched by a
  change.
- **Deterministic search.** When propagation stalls, the solver branches
  on the placements of the most constrained line (or, failing that, on a
  single cell in the most determined row/column), trying placements in a
  deterministic order. Search budgets are counts of nodes and line solves,
  never the wall clock, so two runs produce identical bytes.
- **Divide and concur.** For puzzles the search cannot finish, a
  Douglas–Rachford projection solver takes over: a real-valued belief per
  cell, each row and column projected onto its nearest valid placement by
  an exact min-cost DP, iterated with beta = 0.2, plus a deterministic
  kick when the projections stop agreeing and an exact polish of the few
  cells where they disagree. Budgets are iteration counts, never the
  clock.
- **Safe fallback.** If a puzzle exhausts its work budget, the solver
  still writes a well-formed grid (the propagated partial solution with
  unknowns left empty), so the instance stays answered in format.

## Local results (practice set)

- Score **800,000** (8 of 10 instances solved), vs the house baseline
  `line-guess 1.0.0` at 200,000 on the same set, and vs v1's 500,000.
- Full practice run takes ~24 s locally, well inside the 60 s wall
  budget; two consecutive runs produce byte-identical outputs.

## License

MIT (see `LICENSE`).
