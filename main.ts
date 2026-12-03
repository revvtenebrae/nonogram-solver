// Nonogram solver: exact per-line constraint propagation (forward/backward DP
// over block placements) plus deterministic depth-first search. The search
// branches on the single unknown cell in the most determined row/column,
// trying the more likely value first by clue density. Work budgets are
// counts, never the clock, and nothing random is used, so the same input
// always produces the same bytes. Written for the make.fun nonogram bounty.
// Node 22, erasable TypeScript only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets (counts, never the clock). Tight enough that
// the whole 10-puzzle set stays well inside the 60 s wall budget.
let lineSolves = 0;
let nodes = 0;
const NODE_CAP = 2000;
const LINE_CAP = 60000;

type Puzzle = {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  density: number;
};

// Scratch DP tables, reused across lineSolve calls (single-threaded).
const MAXN = 72;
const MAXK = 48;
const prefBuf = new Uint8Array(MAXK * MAXN);
const suffBuf = new Uint8Array(MAXK * MAXN);

// Exact single-line solver. ln holds -1 unknown, 0 empty, 1 filled.
// Returns the line with every forced cell filled in, or null on contradiction.
function lineSolve(clues: number[], ln: Int8Array, n: number): Int8Array | null {
  lineSolves++;
  const k = clues.length;
  const stride = n + 1;
  const bad = new Int16Array(n + 1);
  const fill = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) {
    bad[i + 1] = bad[i] + (ln[i] === 0 ? 1 : 0);
    fill[i + 1] = fill[i] + (ln[i] === 1 ? 1 : 0);
  }
  const P = (j: number, i: number): number => prefBuf[j * stride + i]!;
  const setP = (j: number, i: number, v: number): void => {
    prefBuf[j * stride + i] = v;
  };
  const S = (j: number, i: number): number => suffBuf[j * stride + i]!;
  const setS = (j: number, i: number, v: number): void => {
    suffBuf[j * stride + i] = v;
  };
  // Boundary entries the DP reads but the loops below never write: a fresh
  // table would hold 0 there, but these buffers are reused across calls.
  for (let j = 0; j <= k; j++) {
    setP(j, 0, j === 0 ? 1 : 0);
    setS(j, n, j === k ? 1 : 0);
  }
  setP(0, 0, 1);
  for (let i = 1; i <= n; i++) setP(0, i, fill[i] === 0 ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (ln[i - 1] !== 1 && P(j, i - 1)) v = 1;
      if (!v && i >= len && bad[i] - bad[i - len] === 0) {
        if (i - len === 0) {
          if (j === 1) v = 1;
        } else if (ln[i - len - 1] !== 1 && P(j - 1, i - len - 1)) {
          v = 1;
        }
      }
      setP(j, i, v);
    }
  }
  if (!P(k, n)) return null;
  setS(k, n, 1);
  for (let i = n - 1; i >= 0; i--) {
    setS(k, i, fill[n] - fill[i] === 0 ? 1 : 0);
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clues[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (ln[i] !== 1 && S(j, i + 1)) v = 1;
      if (!v && i + len <= n && bad[i + len] - bad[i] === 0) {
        const e = i + len;
        if (e === n) {
          if (j + 1 === k) v = 1;
        } else if (ln[e] !== 1 && S(j + 1, e + 1)) {
          v = 1;
        }
      }
      setS(j, i, v);
    }
  }
  const out = new Int8Array(n);
  for (let p = 0; p < n; p++) {
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (P(j, p) && S(j, p + 1)) { canEmpty = 1; break; }
    }
    let canFill = 0;
    for (let b = 0; b < k; b++) {
      const len = clues[b]!;
      const sMin = Math.max(0, p - len + 1);
      const sMax = Math.min(p, n - len);
      for (let s = sMin; s <= sMax; s++) {
        if (bad[s + len] - bad[s] !== 0) continue;
        let before = 0;
        if (s === 0) before = b === 0 ? 1 : 0;
        else before = ln[s - 1] !== 1 && P(b, s - 1) ? 1 : 0;
        if (!before) continue;
        const e = s + len;
        let after = 0;
        if (e === n) after = b + 1 === k ? 1 : 0;
        else after = ln[e] !== 1 && S(b + 1, e + 1) ? 1 : 0;
        if (after) { canFill = 1; break; }
      }
      if (canFill) break;
    }
    if (ln[p] === 1) {
      if (!canFill) return null;
      out[p] = 1;
    } else if (ln[p] === 0) {
      if (!canEmpty) return null;
      out[p] = 0;
    } else {
      if (!canEmpty && !canFill) return null;
      if (canFill && !canEmpty) out[p] = 1;
      else if (canEmpty && !canFill) out[p] = 0;
      else out[p] = -1;
    }
  }
  return out;
}

// Propagate line solving to a fixed point, starting from the given seed
// lines. Only lines touched by a change are re-solved. False on contradiction.
function propagate(p: Puzzle, g: Int8Array, seedR: number[], seedC: number[]): boolean {
  const { w, h } = p;
  const qR: number[] = seedR.slice();
  const qC: number[] = seedC.slice();
  const inR = new Uint8Array(h);
  const inC = new Uint8Array(w);
  for (const r of qR) inR[r] = 1;
  for (const c of qC) inC[c] = 1;
  const buf = new Int8Array(Math.max(w, h));
  while (qR.length > 0 || qC.length > 0) {
    while (qR.length > 0) {
      const r = qR.pop()!;
      inR[r] = 0;
      for (let i = 0; i < w; i++) buf[i] = g[r * w + i]!;
      const res = lineSolve(p.rows[r]!, buf, w);
      if (!res) return false;
      for (let i = 0; i < w; i++) {
        if (res[i] !== -1 && g[r * w + i] === -1) {
          g[r * w + i] = res[i]!;
          if (!inC[i]) { qC.push(i); inC[i] = 1; }
        }
      }
    }
    while (qC.length > 0) {
      const c = qC.pop()!;
      inC[c] = 0;
      for (let i = 0; i < h; i++) buf[i] = g[i * w + c]!;
      const res = lineSolve(p.cols[c]!, buf, h);
      if (!res) return false;
      for (let i = 0; i < h; i++) {
        if (res[i] !== -1 && g[i * w + c] === -1) {
          g[i * w + c] = res[i]!;
          if (!inR[i]) { qR.push(i); inR[i] = 1; }
        }
      }
    }
  }
  return true;
}

function hasUnknown(g: Int8Array): boolean {
  for (let i = 0; i < g.length; i++) if (g[i] === -1) return true;
  return false;
}

function overBudget(): boolean {
  return nodes > NODE_CAP || lineSolves > LINE_CAP;
}

// Depth-first search: propagate, then branch on the unknown cell in the
// most determined row/column, trying the more likely value first.
function search(p: Puzzle, g: Int8Array, seedR: number[], seedC: number[]): Int8Array | null {
  nodes++;
  if (overBudget()) return null;
  if (!propagate(p, g, seedR, seedC)) return null;
  if (!hasUnknown(g)) return g;
  const { w, h } = p;
  const rowKnown = new Int16Array(h);
  const colKnown = new Int16Array(w);
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (g[r * w + c] !== -1) { rowKnown[r]!++; colKnown[c]!++; }
    }
  }
  let best = -1;
  let bestScore = -1;
  for (let i = 0; i < w * h; i++) {
    if (g[i] === -1) {
      const r = Math.floor(i / w);
      const c = i % w;
      const s = rowKnown[r]! + colKnown[c]!;
      if (s > bestScore) { bestScore = s; best = i; }
    }
  }
  if (best === -1) return g;
  const br = Math.floor(best / w);
  const bc = best % w;
  const first = p.density >= 0.5 ? 1 : 0;
  for (let t = 0; t < 2; t++) {
    const v = t === 0 ? first : 1 - first;
    const g2 = new Int8Array(g);
    g2[best] = v;
    const r = search(p, g2, [br], [bc]);
    if (r) return r;
    if (overBudget()) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  nodes = 0;
  lineSolves = 0;
  const allR: number[] = [];
  const allC: number[] = [];
  for (let r = 0; r < p.h; r++) allR.push(r);
  for (let c = 0; c < p.w; c++) allC.push(c);
  const g = new Int8Array(p.w * p.h).fill(-1);
  const solved = search(p, g, allR, allC);
  if (solved) return solved;
  // Work budget exhausted or search failed: fall back to the propagated
  // partial grid with unknowns left empty, still in the required format.
  const g2 = new Int8Array(p.w * p.h).fill(-1);
  propagate(p, g2, allR, allC);
  for (let i = 0; i < g2.length; i++) if (g2[i] === -1) g2[i] = 0;
  return g2;
}

function parsePuzzle(txt: string): Puzzle {
  const lines = txt
    .split('\n')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const parts = lines[0]!.split(/\s+/).map(Number);
  const w = parts[0]!;
  const h = parts[1]!;
  const readClue = (s: string): number[] => {
    const nums = s.split(/\s+/).map(Number);
    return nums.length === 1 && nums[0] === 0 ? [] : nums;
  };
  const rows: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(readClue(lines[1 + r]!));
  const cols: number[][] = [];
  for (let c = 0; c < w; c++) cols.push(readClue(lines[1 + h + c]!));
  let filled = 0;
  for (const r of rows) for (const x of r) filled += x;
  return { w, h, rows, cols, density: filled / (w * h) };
}

for (const id of readdirSync(IN).sort()) {
  const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const g = solvePuzzle(p);
  const out: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s = '';
    for (let c = 0; c < p.w; c++) s += g[r * p.w + c] === 1 ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), out.join('\n') + '\n');
}
