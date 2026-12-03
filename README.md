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
  on the unknown cell in the most determined row/column, trying the more
  likely value first (by clue density). Search budgets are counts of
  nodes and line solves, never the wall clock, so two runs produce
  identical bytes.
- **Safe fallback.** If a puzzle exhausts its work budget, the solver
  still writes a well-formed grid (the propagated partial solution with
  unknowns left empty), so the instance stays answered in format.

## Local results (practice set)

- Score **500,000** (5 of 10 instances solved), vs the house baseline
  `line-guess 1.0.0` at 200,000 on the same set.
- Full practice run takes ~14 s locally, well inside the 60 s wall
  budget; two consecutive runs produce byte-identical outputs.

## License

MIT (see `LICENSE`).
