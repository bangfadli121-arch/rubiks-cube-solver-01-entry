// Rubik's Cube Solver — a from-scratch two-phase (Kociemba-style) solver.
//
// One program answers a whole set of 10 scrambled 3x3x3 cubes in a single run:
//   node main.ts            (Node 22; plain JavaScript, no dependencies)
// It reads MAKEFUN_INPUT_DIR (default /input)/<id>/cube.txt — a 54-letter
// facelet string in Kociemba order (faces U, R, F, D, L, B) — and writes
// MAKEFUN_OUTPUT_DIR (default /output)/<id>/solution.txt with the solving
// moves separated by spaces, in the half-turn metric.
//
// Method
// ------
// The cube is kept as a cubie model (corner/edge permutation + orientation).
// The search is Herbert Kociemba's two-phase algorithm, implemented here from
// the algorithm's description (not copied from any solver):
//   phase 1: reach the subgroup G1 (all corners/edges oriented, UD-slice
//            edges inside the slice) with any of the 18 face moves;
//   phase 2: solve inside G1 using only U/D quarter turns and R/L/F/B half
//            turns, which keep the cube inside G1.
// Both phases are iterative-deepening depth-first searches (IDA*) guided by
// pruning tables that are generated at runtime by breadth-first search, so
// the repository ships no lookup tables at all:
//   phase 1: twist x flip (2187 x 2048), slice x flip (495 x 2048),
//            slice x twist (495 x 2187);
//   phase 2: corner permutation (40320), edge permutation of the 8 non-slice
//            edges (40320), slice-edge permutation (24), all over G1 moves.
// The outer loop raises the phase-1 depth limit from its lower bound, and at
// every G1 state reached it finds that state's shortest phase-2 solution,
// keeping the best total. Search is cut off by NODE COUNT only — never by
// the wall clock — so two executions write byte-identical output
// (deterministic).
// Move-order pruning: never repeat a face, and of two commuting opposite
// faces only the order with the smaller face number is allowed.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
const FACES = 'URFDLB';
// Corners: URF UFL ULB UBR DFR DLF DBL DRB.  Edges: UR UF UL UB DR DF DL DB
// FR FL BL BR.  A face turn is a cubie permutation + orientation changes.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of U R F D L B
const G1 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // U U2 U' R2 F2 D D2 D' L2 B2
const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];

// The 18 moves as cubie tables: MOVE18[m] = BASIC[face] applied (power+1)
// times, with (a*b)[to] = a[b[to]] (same multiplication as the checker's).
const MOVE18 = [];
{
  const ID = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  const mul = (a, b) => {
    const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
    for (let to = 0; to < 8; to++) { const f = b.cp[to]; cp[to] = a.cp[f]; co[to] = (a.co[f] + b.co[to]) % 3; }
    for (let to = 0; to < 12; to++) { const f = b.ep[to]; ep[to] = a.ep[f]; eo[to] = (a.eo[f] + b.eo[to]) % 2; }
    return { cp, co, ep, eo };
  };
  for (let m = 0; m < 18; m++) {
    let cur = ID;
    const times = (m % 3) + 1;
    for (let k = 0; k < times; k++) cur = mul(cur, BASIC[(m / 3) | 0]);
    MOVE18.push(cur);
  }
}
const EP18 = MOVE18.map((mv) => mv.ep); // edge permutation of each move

// Facelet positions (Kociemba order: faces U R F D L B, 9 facelets each).
const _f = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [_f('U', 9), _f('R', 1), _f('F', 3)], [_f('U', 7), _f('F', 1), _f('L', 3)],
  [_f('U', 1), _f('L', 1), _f('B', 3)], [_f('U', 3), _f('B', 1), _f('R', 3)],
  [_f('D', 3), _f('F', 9), _f('R', 7)], [_f('D', 1), _f('L', 9), _f('F', 7)],
  [_f('D', 7), _f('B', 9), _f('L', 7)], [_f('D', 9), _f('R', 9), _f('B', 7)],
];
const EDGE_FACELET = [
  [_f('U', 6), _f('R', 2)], [_f('U', 8), _f('F', 2)], [_f('U', 4), _f('L', 2)], [_f('U', 2), _f('B', 2)],
  [_f('D', 6), _f('R', 8)], [_f('D', 2), _f('F', 8)], [_f('D', 4), _f('L', 8)], [_f('D', 8), _f('B', 8)],
  [_f('F', 6), _f('R', 4)], [_f('F', 4), _f('L', 6)], [_f('B', 6), _f('L', 4)], [_f('B', 4), _f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function makeCube() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}

function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = makeCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j; c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j; c.eo[i] = o;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++)
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++)
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function cnk(n, k) {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}
function permIndex(p, n) {
  let idx = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx = idx * (n - i) + c;
  }
  return idx;
}
function indexToPerm(idx, n) {
  const p = new Array(n);
  const used = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const c = (idx / f) | 0;
    idx %= f;
    let cnt = -1;
    for (let j = 0; j < n; j++) {
      if (!used[j]) { cnt++; if (cnt === c) { p[i] = j; used[j] = true; break; } }
    }
  }
  return p;
}
// Twist: co[0..6] as base-3 digits (co[7] follows from the sum rule).
function twistOf(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function twistDecode(t, co) {
  let s = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; s += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
}
// Flip: eo[0..10] as bits, eo[0] most significant (eo[11] follows from parity).
function flipOf(eo) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; }
function flipDecode(f, eo) {
  let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (f >> (10 - i)) & 1; s += eo[i]; }
  eo[11] = s % 2;
}
// Slice: rank of the 4 UD-slice-edge slots, counted so the solved cube is 0:
// reverse the slot numbers (slot s -> 11-s) and rank the reversed set.
function sliceOf(ep) {
  const slots = [];
  for (let s = 0; s < 12; s++) if (ep[s] >= 8) slots.push(s);
  let r = 0;
  for (let j = 0; j < 4; j++) r += cnk(11 - slots[3 - j], j + 1);
  return r;
}
function sliceUnrank(r) {
  const u = [];
  let rem = r;
  for (let k = 4; k >= 1; k--) {
    let n = k - 1;
    while (cnk(n + 1, k) <= rem) n++;
    u.unshift(n);
    rem -= cnk(n, k);
  }
  return [11 - u[3], 11 - u[2], 11 - u[1], 11 - u[0]];
}
function cpOf(cp) { return permIndex(cp, 8); }
// Edge permutation of the 8 non-slice edges over slots 0..7 (slice = 0 states).
function ep8Of(ep) { const p = new Array(8); for (let s = 0; s < 8; s++) p[s] = ep[s]; return permIndex(p, 8); }
// Permutation of the 4 slice edges over slots 8..11 (slice = 0 states).
function spOf(ep) { const p = new Array(4); for (let s = 0; s < 4; s++) p[s] = ep[8 + s] - 8; return permIndex(p, 4); }

// ---------------------------------------------------------------- move tables
// All tables are built at runtime from the move definitions above.
let TWISTMOVE, FLIPMOVE, SLICEMOVE, CPMOVE, EP8MOVE, SPMOVE;
function buildMoveTables() {
  const co = new Array(8), nco = new Array(8);
  const eo = new Array(12), neo = new Array(12);
  const ep = new Array(12), nep = new Array(12);
  const cp = new Array(8), ncp = new Array(8);

  TWISTMOVE = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    twistDecode(t, co);
    for (let m = 0; m < 18; m++) {
      const mv = MOVE18[m];
      for (let to = 0; to < 7; to++) nco[to] = (co[mv.cp[to]] + mv.co[to]) % 3;
      TWISTMOVE[t * 18 + m] = twistOf(nco);
    }
  }
  FLIPMOVE = new Uint16Array(2048 * 18);
  for (let f = 0; f < 2048; f++) {
    flipDecode(f, eo);
    for (let m = 0; m < 18; m++) {
      const mv = MOVE18[m];
      for (let to = 0; to < 11; to++) neo[to] = (eo[mv.ep[to]] + mv.eo[to]) % 2;
      FLIPMOVE[f * 18 + m] = flipOf(neo);
    }
  }
  SLICEMOVE = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    const slots = sliceUnrank(s);
    let ni = 0, si = 0;
    for (let slot = 0; slot < 12; slot++) {
      if (si < 4 && slots[si] === slot) { ep[slot] = 8 + si; si++; } else { ep[slot] = ni; ni++; }
    }
    for (let m = 0; m < 18; m++) {
      const mv = MOVE18[m];
      for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
      SLICEMOVE[s * 18 + m] = sliceOf(nep);
    }
  }
  CPMOVE = new Uint16Array(40320 * 18);
  for (let v = 0; v < 40320; v++) {
    const p = indexToPerm(v, 8);
    for (let m = 0; m < 18; m++) {
      const mv = MOVE18[m];
      for (let to = 0; to < 8; to++) ncp[to] = p[mv.cp[to]];
      CPMOVE[v * 18 + m] = permIndex(ncp, 8);
    }
  }
  EP8MOVE = new Uint16Array(40320 * 18);
  for (let v = 0; v < 40320; v++) {
    const p = indexToPerm(v, 8);
    for (let s = 0; s < 8; s++) ep[s] = p[s];
    for (let s = 8; s < 12; s++) ep[s] = s;
    for (const m of G1) { // only G1 moves keep the slice edges in the slice
      const mv = MOVE18[m];
      for (let to = 0; to < 8; to++) nep[to] = ep[mv.ep[to]];
      EP8MOVE[v * 18 + m] = permIndex(nep, 8);
    }
  }
  SPMOVE = new Uint8Array(24 * 18);
  for (let v = 0; v < 24; v++) {
    const p = indexToPerm(v, 4);
    for (let s = 0; s < 8; s++) ep[s] = s;
    for (let s = 0; s < 4; s++) ep[8 + s] = 8 + p[s];
    for (const m of G1) {
      const mv = MOVE18[m];
      for (let to = 0; to < 4; to++) nep[to] = ep[mv.ep[8 + to]] - 8;
      SPMOVE[v * 18 + m] = permIndex(nep, 4);
    }
  }
}

// ---------------------------------------------------------------- pruning tables
function bfsSingle(nStates, table, moves) {
  const prun = new Int8Array(nStates).fill(-1);
  const q = new Int32Array(nStates);
  prun[0] = 0; q[0] = 0;
  let qh = 0, qt = 1;
  while (qh < qt) {
    const s = q[qh++];
    const d = prun[s] + 1;
    const base = s * 18;
    for (let i = 0; i < moves.length; i++) {
      const ns = table[base + moves[i]];
      if (prun[ns] < 0) { prun[ns] = d; q[qt++] = ns; }
    }
  }
  return prun;
}
function bfsPair(nA, nB, tableA, tableB, moves) {
  const n = nA * nB;
  const prun = new Int8Array(n).fill(-1);
  const q = new Int32Array(n);
  prun[0] = 0; q[0] = 0;
  let qh = 0, qt = 1;
  while (qh < qt) {
    const s = q[qh++];
    const a = (s / nB) | 0, b = s - a * nB;
    const d = prun[s] + 1;
    const ba = a * 18, bb = b * 18;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const ns = tableA[ba + m] * nB + tableB[bb + m];
      if (prun[ns] < 0) { prun[ns] = d; q[qt++] = ns; }
    }
  }
  return prun;
}

let TF_PRUN, SF_PRUN, ST_PRUN, CP_PRUN, EP8_PRUN, SP_PRUN, SPCP_PRUN, SPEP8_PRUN;
function buildPruningTables() {
  TF_PRUN = bfsPair(2187, 2048, TWISTMOVE, FLIPMOVE, ALL18);
  SF_PRUN = bfsPair(495, 2048, SLICEMOVE, FLIPMOVE, ALL18);
  ST_PRUN = bfsPair(495, 2187, SLICEMOVE, TWISTMOVE, ALL18);
  CP_PRUN = bfsSingle(40320, CPMOVE, G1);
  EP8_PRUN = bfsSingle(40320, EP8MOVE, G1);
  SP_PRUN = bfsSingle(24, SPMOVE, G1);
  // Joint phase-2 tables: (slice permutation, corner permutation) and
  // (slice permutation, edge permutation). A joint distance is exact for
  // fixing both coordinates at once, so it prunes far better than the
  // separate tables' maximum.
  SPCP_PRUN = bfsPair(24, 40320, SPMOVE, CPMOVE, G1);
  SPEP8_PRUN = bfsPair(24, 40320, SPMOVE, EP8MOVE, G1);
}

// ---------------------------------------------------------------- search
// Node budget only (no clock): deterministic across executions.
// Strategy: iterate the phase-1 depth limit d1max upward from its lower
// bound. At every G1 state the phase-1 search reaches, run phase 2 with
// increasing limits to find that state's shortest phase-2 solution, and keep
// the best total found. A deeper phase-1 level cannot beat a best total of
// d1max + 1 or less, so the loop stops there. This explores each phase-1
// depth once instead of once per total length.
const CUBE_CAP = 15000000;      // nodes allowed per cube over all levels
const LEVEL_CAP = 8000000;      // nodes allowed per phase-1 depth level
const P2_ATTEMPT_CAP = 100000;  // nodes allowed for one phase-2 attempt

let nodes = 0;
let cubeCap = CUBE_CAP;
let levelCap = 0;
let aborted = false;      // cube budget exhausted: unwind everything
let levelAborted = false; // current level's budget exhausted: stop the level
let p2aborted = false;    // current phase-2 attempt hit its cap: abandon it
let curP2Cap = 0;
let bestLen = Infinity;
let bestMoves = null;
let solD2 = 0;

// Phase-1 path state, indexed by depth. The edge permutation is NOT kept
// incrementally (that would copy 12 entries per node): it is rebuilt by
// replaying the move path, which only happens at the rare G1 states.
const P1T = new Int32Array(40), P1F = new Int32Array(40), P1S = new Int32Array(40), P1CP = new Int32Array(40);
const P1MOVE = new Int8Array(40);
const INIT_EP = new Uint8Array(12);
const REP_EP = new Uint8Array(12);
const TMP_EP = new Uint8Array(12);
// Phase-2 path state, indexed by depth.
const P2CP = new Int32Array(40), P2EP8 = new Int32Array(40), P2SP = new Int32Array(40);
const P2MOVE = new Int8Array(40);

function phase2(d, maxD, lastFace) {
  if (aborted || p2aborted || levelAborted) return false;
  if (++nodes > cubeCap) { aborted = true; return false; }
  if (nodes > levelCap) { levelAborted = true; return false; }
  if (nodes > curP2Cap) { p2aborted = true; return false; }
  if (P2CP[d] === 0 && P2EP8[d] === 0 && P2SP[d] === 0) { solD2 = d; return true; }
  if (d === maxD) return false;
  const rem = maxD - d;
  let h = SPCP_PRUN[P2SP[d] * 40320 + P2CP[d]];
  const h2 = SPEP8_PRUN[P2SP[d] * 40320 + P2EP8[d]]; if (h2 > h) h = h2;
  if (h > rem) return false;
  for (let i = 0; i < 10; i++) {
    const m = G1[i];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && face === OPP[lastFace] && lastFace > face) continue;
    P2CP[d + 1] = CPMOVE[P2CP[d] * 18 + m];
    P2EP8[d + 1] = EP8MOVE[P2EP8[d] * 18 + m];
    P2SP[d + 1] = SPMOVE[P2SP[d] * 18 + m];
    P2MOVE[d] = m;
    if (phase2(d + 1, maxD, face)) return true;
    if (aborted || p2aborted || levelAborted) return false;
  }
  return false;
}

// Phase-1 DFS to depth d1max. At every G1 state, find that state's shortest
// phase-2 solution (if it can improve the best total) and record it.
function phase1Best(d, d1max, lastFace) {
  if (aborted || levelAborted) return;
  if (++nodes > cubeCap) { aborted = true; return; }
  if (nodes > levelCap) { levelAborted = true; return; }
  const t = P1T[d], f = P1F[d], s = P1S[d];
  if (t === 0 && f === 0 && s === 0) {
    P2CP[0] = P1CP[d];
    // Rebuild the edge permutation by replaying the phase-1 move path.
    for (let i = 0; i < 12; i++) REP_EP[i] = INIT_EP[i];
    for (let k = 0; k < d; k++) {
      const mep = EP18[P1MOVE[k]];
      for (let i = 0; i < 12; i++) TMP_EP[i] = REP_EP[mep[i]];
      for (let i = 0; i < 12; i++) REP_EP[i] = TMP_EP[i];
    }
    P2EP8[0] = ep8Of(REP_EP);
    P2SP[0] = spOf(REP_EP);
    let h2 = SPCP_PRUN[P2SP[0] * 40320 + P2CP[0]];
    const a = SPEP8_PRUN[P2SP[0] * 40320 + P2EP8[0]]; if (a > h2) h2 = a;
    const maxLim = bestLen === Infinity ? 18 : bestLen - d - 1;
    for (let lim = h2; lim <= Math.min(18, maxLim); lim++) {
      p2aborted = false;
      curP2Cap = nodes + P2_ATTEMPT_CAP;
      if (phase2(0, lim, lastFace)) {
        const total = d + solD2;
        if (total < bestLen) {
          bestLen = total;
          bestMoves = new Array(total);
          for (let i = 0; i < d; i++) bestMoves[i] = P1MOVE[i];
          for (let i = 0; i < solD2; i++) bestMoves[d + i] = P2MOVE[i];
        }
        break; // shortest phase-2 solution for this state
      }
      if (aborted || levelAborted) return;
      if (p2aborted) break; // give up on this state, keep searching phase 1
    }
  }
  if (d === d1max) return;
  const rem = d1max - d;
  let h = TF_PRUN[t * 2048 + f];
  const h2b = SF_PRUN[s * 2048 + f]; if (h2b > h) h = h2b;
  const h3b = ST_PRUN[s * 2187 + t]; if (h3b > h) h = h3b;
  if (h > rem) return;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && face === OPP[lastFace] && lastFace > face) continue;
    P1T[d + 1] = TWISTMOVE[t * 18 + m];
    P1F[d + 1] = FLIPMOVE[f * 18 + m];
    P1S[d + 1] = SLICEMOVE[s * 18 + m];
    P1CP[d + 1] = CPMOVE[P1CP[d] * 18 + m];
    P1MOVE[d] = m;
    phase1Best(d + 1, d1max, face);
    if (aborted || levelAborted) return;
  }
}

function solveCube(cube) {
  P1T[0] = twistOf(cube.co);
  P1F[0] = flipOf(cube.eo);
  P1S[0] = sliceOf(cube.ep);
  P1CP[0] = cpOf(cube.cp);
  for (let i = 0; i < 12; i++) INIT_EP[i] = cube.ep[i];
  if (P1T[0] === 0 && P1F[0] === 0 && P1S[0] === 0 && P1CP[0] === 0 && ep8Of(cube.ep) === 0 && spOf(cube.ep) === 0) return [];
  nodes = 0;
  cubeCap = CUBE_CAP;
  aborted = false;
  levelAborted = false;
  bestLen = Infinity;
  bestMoves = null;
  const h1root = Math.max(
    TF_PRUN[P1T[0] * 2048 + P1F[0]],
    SF_PRUN[P1S[0] * 2048 + P1F[0]],
    ST_PRUN[P1S[0] * 2187 + P1T[0]],
  );
  for (let d1max = h1root; d1max <= 12; d1max++) {
    levelCap = nodes + LEVEL_CAP;
    levelAborted = false;
    phase1Best(0, d1max, -1);
    if (aborted) break;
    if (bestMoves !== null && bestLen <= d1max + 2) break;
    if (levelAborted && bestMoves !== null) break;
  }
  if (bestMoves !== null) return bestMoves;
  // Last resort: one more pass with a fresh budget.
  nodes = 0;
  cubeCap = 2000000;
  levelCap = 2000000;
  aborted = false;
  levelAborted = false;
  phase1Best(0, 12, -1);
  if (bestMoves !== null) return bestMoves;
  return null;
}

// ---------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildMoveTables();
buildPruningTables();

for (const id of readdirSync(I).sort()) {
  let text = '';
  try {
    const s = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(s);
    if (cube) {
      const moves = solveCube(cube);
      if (moves) text = moves.map(moveName).join(' ');
    }
  } catch {
    text = '';
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), text === '' ? '\n' : text + '\n');
}
