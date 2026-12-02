// Nonogram solver.
//
// Approach: exact line-constraint propagation (a boolean DP computes,
// for every row/column clue, the cells forced by all consistent
// placements) iterated to a fixpoint, then a depth-first search guided
// by loopy belief propagation marginals (weighted counting DP over the
// same line placements). Stalled searches are unstuck with full
// probing (try both values of every unknown cell, keep what both
// trials agree on), and small residuals are finished exactly by
// branching over the completions of the line with the fewest left.
//
// Determinism / time safety: the search never reads the clock. Every
// puzzle runs under a fixed budget of search nodes and propagation
// work, and the whole set under a global budget, so the outputs are
// byte-identical on any machine. A puzzle that exhausts its budget
// still gets a well-formed answer from propagation alone.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function pref(v, b) {
  const n = v.length, m = b.length;
  const pe = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (v[i] === 2 ? 1 : 0);
  const P = [];
  for (let i = 0; i <= n; i++) P.push(new Uint8Array(m + 1));
  P[0][0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let ok = 0;
      if (v[i - 1] !== 1 && P[i - 1][j]) ok = 1;
      if (!ok && j > 0) {
        const s = i - b[j - 1];
        if (s >= 0 && pe[i] - pe[s] === 0 &&
            (s === 0 ? P[0][j - 1] : (v[s - 1] !== 1 && P[s - 1][j - 1]))) ok = 1;
      }
      P[i][j] = ok;
    }
  }
  return P;
}

function lineForced(v, b) {
  const n = v.length, m = b.length;
  const P = pref(v, b);
  if (!P[n][m]) return null;
  const Q = pref(Int8Array.from(v).reverse(), [...b].reverse());
  const pe = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (v[i] === 2 ? 1 : 0);
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < m; j++) {
    const L = b[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      if (pe[e] - pe[s] !== 0) continue;
      const left = s === 0 ? j === 0 : (v[s - 1] !== 1 && P[s - 1][j]);
      if (!left) continue;
      const right = e === n ? j === m - 1 : (v[e] !== 1 && Q[n - e - 1][m - j - 1]);
      if (right) { diff[s]++; diff[e]--; }
    }
  }
  const out = new Int8Array(n);
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    const canF = cover > 0;
    let canE = false;
    if (v[i] !== 1) {
      for (let j = 0; j <= m && !canE; j++) {
        if (P[i][j] && Q[n - i - 1][m - j]) canE = true;
      }
    }
    if (!canF && !canE) return null;
    out[i] = canF && !canE ? 1 : canE && !canF ? 2 : 0;
  }
  return out;
}

// Counting DP: F[i][j] / B[i][j] = number of completions (doubles).
function lineInfo(v, b) {
  const n = v.length, m = b.length;
  const pe = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (v[i] === 2 ? 1 : 0);
  const F = [], B = [];
  for (let i = 0; i <= n; i++) { F.push(new Float64Array(m + 1)); B.push(new Float64Array(m + 1)); }
  F[0][0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let c = v[i - 1] !== 1 ? F[i - 1][j] : 0;
      if (j > 0) {
        const s = i - b[j - 1];
        if (s >= 0 && pe[i] - pe[s] === 0) {
          c += s === 0 ? F[0][j - 1] : (v[s - 1] !== 1 ? F[s - 1][j - 1] : 0);
        }
      }
      F[i][j] = c;
    }
  }
  B[n][m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let c = v[i] !== 1 ? B[i + 1][j] : 0;
      if (j < m) {
        const e = i + b[j];
        if (e <= n && pe[e] - pe[i] === 0) {
          c += e === n ? (j === m - 1 ? 1 : 0) : (v[e] !== 1 ? B[e + 1][j + 1] : 0);
        }
      }
      B[i][j] = c;
    }
  }
  return { F, B, total: F[n][m] };
}

function lineFilledWays(v, b, { F, B }) {
  const n = v.length, m = b.length;
  const pe = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (v[i] === 2 ? 1 : 0);
  const diff = new Float64Array(n + 1);
  for (let j = 0; j < m; j++) {
    const L = b[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      if (pe[e] - pe[s] !== 0) continue;
      const left = s === 0 ? (j === 0 ? 1 : 0) : (v[s - 1] !== 1 ? F[s - 1][j] : 0);
      if (!left) continue;
      const right = e === n ? (j === m - 1 ? 1 : 0) : (v[e] !== 1 ? B[e + 1][j + 1] : 0);
      if (!right) continue;
      diff[s] += left * right;
      diff[e] -= left * right;
    }
  }
  const fw = new Float64Array(n);
  let cover = 0;
  for (let i = 0; i < n; i++) { cover += diff[i]; fw[i] = cover; }
  return fw;
}

// Enumerate completions of a line, likeliest (by suffix counts) first;
// cb(acc) returning true stops.
function enumerateLine(v, b, { B }, cb) {
  const n = v.length, m = b.length;
  const acc = new Int8Array(n);
  const rem = new Int32Array(m + 1);
  for (let j = m - 1; j >= 0; j--) rem[j] = b[j] + (j === m - 1 ? 0 : 1 + rem[j + 1]);
  function rec(pos, j) {
    if (j === m) {
      for (let t = pos; t < n; t++) {
        if (v[t] === 1) return false;
        acc[t] = 2;
      }
      return cb(acc);
    }
    const L = b[j];
    const maxS = n - L - (j < m - 1 ? 1 + rem[j + 1] : 0);
    const starts = [];
    for (let s = pos; s <= maxS; s++) {
      let ok = true;
      for (let t = pos; t < s && ok; t++) if (v[t] === 1) ok = false;
      for (let t = s; t < s + L && ok; t++) if (v[t] === 2) ok = false;
      if (!ok) continue;
      const e = s + L;
      let ways = 1;
      if (j < m - 1) {
        if (v[e] === 1) continue;
        ways = B[e + 1][j + 1];
        if (!ways) continue;
      }
      starts.push([ways, s]);
    }
    starts.sort((x, z) => z[0] - x[0]);
    for (const [, s] of starts) {
      const e = s + L;
      for (let t = pos; t < s; t++) acc[t] = 2;
      for (let t = s; t < e; t++) acc[t] = 1;
      if (j < m - 1) acc[e] = 2;
      if (rec(e + (j < m - 1 ? 1 : 0), j + 1)) return true;
    }
    return false;
  }
  return rec(0, 0);
}

const FS = new Float64Array(71 * 40), BS = new Float64Array(71 * 40);
function lineMessage(v, b, a) {
  const n = v.length, m = b.length, S = m + 1;
  const la = new Float64Array(n + 1), pz = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    la[i + 1] = la[i] + (a[i] > 0 ? Math.log(a[i]) : 0);
    pz[i + 1] = pz[i] + (a[i] === 0 ? 1 : 0);
  }
  const blockW = (s, e) => (pz[e] - pz[s] > 0 ? 0 : Math.exp(la[e] - la[s]));
  const F = FS, B = BS;
  F.fill(0, 0, (n + 1) * S); B.fill(0, 0, (n + 1) * S);
  F[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      let c = (1 - a[i - 1]) * F[(i - 1) * S + j];
      if (j > 0) {
        const s = i - b[j - 1];
        if (s >= 0) {
          const w = blockW(s, i);
          if (w) c += w * (s === 0 ? F[j - 1] : (1 - a[s - 1]) * F[(s - 1) * S + j - 1]);
        }
      }
      F[i * S + j] = c;
    }
  }
  if (!F[n * S + m]) return null;
  B[n * S + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let c = (1 - a[i]) * B[(i + 1) * S + j];
      if (j < m) {
        const e = i + b[j];
        if (e <= n) {
          const w = blockW(i, e);
          if (w) c += w * (e === n ? (j === m - 1 ? 1 : 0) : (1 - a[e]) * B[(e + 1) * S + j + 1]);
        }
      }
      B[i * S + j] = c;
    }
  }
  const diff = new Float64Array(n + 1);
  for (let j = 0; j < m; j++) {
    const L = b[j];
    for (let s = 0; s + L <= n; s++) {
      const e = s + L;
      const left = s === 0 ? (j === 0 ? 1 : 0) : (1 - a[s - 1]) * F[(s - 1) * S + j];
      if (!left) continue;
      const right = e === n ? (j === m - 1 ? 1 : 0) : (1 - a[e]) * B[(e + 1) * S + j + 1];
      if (!right) continue;
      const w = left * right * blockW(s, e);
      diff[s] += w;
      diff[e] -= w;
    }
  }
  const out = new Float64Array(n);
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    let ew = 0;
    for (let j = 0; j <= m; j++) ew += F[i * S + j] * B[(i + 1) * S + j];
    ew *= 1 - a[i];
    const fw = cover;
    if (fw === 0 && ew === 0) out[i] = 0;
    else if (fw === 0) out[i] = -25;
    else if (ew === 0) out[i] = 25;
    else {
      const lo = Math.log(fw / ew) - Math.log(a[i] / (1 - a[i]));
      out[i] = lo > 25 ? 25 : lo < -25 ? -25 : lo;
    }
  }
  return out;
}

function solve(W, H, RC, CC, allow) {
  const lines = [];
  for (let y = 0; y < H; y++) {
    const idx = new Int32Array(W);
    for (let x = 0; x < W; x++) idx[x] = y * W + x;
    lines.push({ idx, clue: RC[y] });
  }
  for (let x = 0; x < W; x++) {
    const idx = new Int32Array(H);
    for (let y = 0; y < H; y++) idx[y] = y * W + x;
    lines.push({ idx, clue: CC[x] });
  }
  let work = 0;
  let exhausted = false;
  let inFallback = false;
  function propagate(g, dirty) {
    const queue = [...dirty];
    const inq = new Set(queue);
    while (queue.length) {
      if (exhausted) return false;
      const li = queue.pop();
      inq.delete(li);
      work++;
      if (work > allow.work && !inFallback) exhausted = true;
      const { idx, clue } = lines[li];
      const v = new Int8Array(idx.length);
      for (let t = 0; t < idx.length; t++) v[t] = g[idx[t]];
      const f = lineForced(v, clue);
      if (!f) return false;
      for (let t = 0; t < idx.length; t++) {
        if (f[t] !== 0 && g[idx[t]] === 0) {
          g[idx[t]] = f[t];
          const other = li < H ? H + t : t;
          if (!inq.has(other)) { inq.add(other); queue.push(other); }
        }
      }
    }
    return true;
  }
  function trialP(g, cell, val) {
    const t = Int8Array.from(g);
    t[cell] = val;
    const ok = propagate(t, new Set([cell / W | 0, H + (cell % W)]));
    let solved = false;
    if (ok) { solved = true; for (let c = 0; c < W * H; c++) if (t[c] === 0) { solved = false; break; } }
    return { t, ok, solved };
  }
  function probe(g) {
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < W * H; cell++) {
        if (g[cell] !== 0) continue;
        const a = trialP(g, cell, 1);
        if (exhausted) return 'stuck';
        if (a.solved) { g.set(a.t); return 'solved'; }
        const b = trialP(g, cell, 2);
        if (exhausted) return 'stuck';
        if (b.solved && !a.ok) { g.set(b.t); return 'solved'; }
        if (!a.ok && !b.ok) return 'contradiction';
        let changed = false;
        if (!a.ok) { g.set(b.t); changed = true; }
        else if (!b.ok) { g.set(a.t); changed = true; }
        else {
          const dirty = new Set();
          for (let i = 0; i < W * H; i++) {
            if (g[i] === 0 && a.t[i] !== 0 && a.t[i] === b.t[i]) {
              g[i] = a.t[i];
              dirty.add(i / W | 0); dirty.add(H + (i % W));
              changed = true;
            }
          }
          if (changed && !propagate(g, dirty)) return 'contradiction';
        }
        if (changed) moved = true;
        if (exhausted) return 'stuck';
      }
    }
    for (let c = 0; c < W * H; c++) if (g[c] === 0) return 'stuck';
    return 'solved';
  }
  const lam = new Float64Array(W * H);
  const msg = lines.map(({ idx }) => new Float64Array(idx.length));
  const sigmoid = (x) => 1 / (1 + Math.exp(x < -30 ? 30 : x > 30 ? -30 : -x));
  function bp(g, sweeps) {
    for (let sweep = 0; sweep < sweeps; sweep++) {
      let maxDelta = 0;
      for (let li = 0; li < lines.length; li++) {
        const { idx, clue } = lines[li];
        const v = new Int8Array(idx.length);
        for (let t = 0; t < idx.length; t++) v[t] = g[idx[t]];
        const a = new Float64Array(idx.length);
        for (let t = 0; t < idx.length; t++) {
          const cell = idx[t];
          a[t] = v[t] === 1 ? 1 : v[t] === 2 ? 0 : sigmoid(lam[cell] - msg[li][t]);
        }
        const mo = lineMessage(v, clue, a);
        if (!mo) continue;
        for (let t = 0; t < idx.length; t++) {
          if (v[t] !== 0) continue;
          const cell = idx[t];
          const delta = 0.5 * (mo[t] - msg[li][t]);
          msg[li][t] += delta;
          lam[cell] += delta;
          if (Math.abs(delta) > maxDelta) maxDelta = Math.abs(delta);
        }
      }
      if (maxDelta < 0.02) break;
    }
    const out = new Float64Array(W * H);
    for (let c = 0; c < W * H; c++) out[c] = g[c] === 1 ? 1 : g[c] === 2 ? 0 : sigmoid(lam[c]);
    return out;
  }
  let nodes = 0, lastProbe = -1000;
  const extract = (li, g) => {
    const { idx } = lines[li];
    const v = new Int8Array(idx.length);
    for (let t = 0; t < idx.length; t++) v[t] = g[idx[t]];
    return v;
  };
  function search(g, dirty, curMarg, margAge) {
    if (exhausted) return null;
    if (!propagate(g, dirty)) return null;
    let unk = 0;
    for (let c = 0; c < W * H; c++) if (g[c] === 0) unk++;
    if (!unk) return g;
    if (++nodes > allow.nodes || work > allow.work) { exhausted = true; return null; }
    if (unk <= 224) {
      const st = probe(g);
      if (exhausted) return null;
      if (st === 'contradiction') return null;
      if (st === 'solved') return g;
      unk = 0;
      for (let c = 0; c < W * H; c++) if (g[c] === 0) unk++;
      if (!unk) return g;
      // Exact endgame: branch over the completions of the line with the
      // fewest completions (or its most balanced cell when many).
      let bestLi = -1, bestInfo = null, bestV = null;
      for (let li = 0; li < lines.length; li++) {
        const v = extract(li, g);
        if (!v.includes(0)) continue;
        const info = lineInfo(v, lines[li].clue);
        if (bestInfo === null || info.total < bestInfo.total) { bestLi = li; bestInfo = info; bestV = v; }
      }
      if (bestLi < 0) return g;
      const { idx, clue } = lines[bestLi];
      if (bestInfo.total <= 512) {
        let found = null;
        enumerateLine(bestV, clue, bestInfo, (acc) => {
          const g2 = Int8Array.from(g);
          const dirty2 = new Set();
          for (let t = 0; t < idx.length; t++) {
            if (g2[idx[t]] === 0 && acc[t] !== 0) {
              g2[idx[t]] = acc[t];
              dirty2.add(bestLi < H ? H + t : t);
            }
          }
          found = search(g2, dirty2, curMarg, margAge);
          return found !== null || exhausted;
        });
        return found;
      }
      const fw = lineFilledWays(bestV, clue, bestInfo);
      const total = bestInfo.total;
      let bt = -1, bScore = Infinity;
      for (let t = 0; t < bestV.length; t++) {
        if (bestV[t] !== 0 || fw[t] === 0 || fw[t] >= total) continue;
        const s = Math.abs(2 * fw[t] - total);
        if (s < bScore) { bScore = s; bt = t; }
      }
      if (bt < 0) return null;
      const cell = idx[bt];
      const order = 2 * fw[bt] >= total ? [1, 2] : [2, 1];
      for (const val of order) {
        const g2 = Int8Array.from(g);
        g2[cell] = val;
        const r = search(g2, new Set([cell / W | 0, H + (cell % W)]), curMarg, margAge);
        if (r) return r;
      }
      return null;
    }
    if (unk <= 1600 && nodes - lastProbe >= 60) {
      lastProbe = nodes;
      const st = probe(g);
      if (exhausted) return null;
      if (st === 'contradiction') return null;
      if (st === 'solved') return g;
      unk = 0;
      for (let c = 0; c < W * H; c++) if (g[c] === 0) unk++;
      if (!unk) return g;
      curMarg = null; margAge = 1e9;
    }
    let cell = -1, bestCert = -1;
    if (curMarg && margAge < 25) {
      for (let c = 0; c < W * H; c++) {
        if (g[c] !== 0) continue;
        const cert = Math.abs(curMarg[c] - 0.5);
        if (cert > bestCert) { bestCert = cert; cell = c; }
      }
      if (bestCert < 0.3) cell = -1;
    }
    if (cell < 0) {
      curMarg = bp(g, nodes === 1 ? 40 : 6);
      margAge = 0;
      bestCert = -1;
      for (let c = 0; c < W * H; c++) {
        if (g[c] !== 0) continue;
        const cert = Math.abs(curMarg[c] - 0.5);
        if (cert > bestCert) { bestCert = cert; cell = c; }
      }
    }
    margAge++;
    const first = curMarg[cell] >= 0.5 ? 1 : 2;
    for (const val of [first, 3 - first]) {
      const g2 = Int8Array.from(g);
      g2[cell] = val;
      const r = search(g2, new Set([cell / W | 0, H + (cell % W)]), curMarg, margAge);
      if (r) return r;
    }
    return null;
  }
  const all = new Set(lines.map((_, i) => i));
  const solved = search(new Int8Array(W * H), all, null, 1e9);
  if (solved) return { g: solved, nodes, work };
  const g = new Int8Array(W * H);
  inFallback = true; // the fallback propagation is cheap and always runs
  propagate(g, all);
  return { g, nodes, work };
}

// Solve smaller grids first so the set-level budget is spent where it
// finishes puzzles; every instance still gets an answer file.
const entries = [];
for (const id of readdirSync(I).sort()) {
  let text;
  try {
    text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const ls = text.trim().split('\n');
  const [W, H] = ls[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  entries.push({ id, W, H, RC: ls.slice(1, 1 + H).map(clue), CC: ls.slice(1 + H, 1 + H + W).map(clue) });
}
entries.sort((a, b) => a.W * a.H - b.W * b.H || (a.id < b.id ? -1 : 1));
const SET_NODES = 12000, SET_WORK = 1100000; // global budget for the set
const MAX_NODES = 2200, MAX_WORK = 200000;   // per-puzzle budget
const KEEP_NODES = 150, KEEP_WORK = 15000;   // reserve kept for later puzzles
let usedNodes = 0, usedWork = 0;
entries.forEach((e, i) => {
  const later = entries.length - i - 1;
  const allow = {
    nodes: Math.max(KEEP_NODES, Math.min(MAX_NODES, SET_NODES - usedNodes - later * KEEP_NODES)),
    work: Math.max(KEEP_WORK, Math.min(MAX_WORK, SET_WORK - usedWork - later * KEEP_WORK)),
  };
  const { g, nodes, work } = solve(e.W, e.H, e.RC, e.CC, allow);
  usedNodes += nodes;
  usedWork += work;
  const rows = [];
  for (let y = 0; y < e.H; y++) {
    let row = '';
    for (let x = 0; x < e.W; x++) row += g[y * e.W + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, e.id), { recursive: true });
  writeFileSync(join(O, e.id, 'solution.txt'), rows.join('\n') + '\n');
});
