// Eva's brain (real RWKV-7, 2026-12-26): does the wrapper behave exactly like the checked engine,
// and are its gradients exact? Everything runs in float64 against finite differences.
//  1. forward(word) gives the SAME logits and state as the engine's own forward (bit for bit)
//  2. one loss over a sequence that mixes words, a vector fed through the new door (forwardVec) and
//     a context vector added to words: every tensor of the model, the vector and the context vector
//     must match finite differences (BPTT through the matrix memory and token shift included)
//  3. a frozen brain (pretrained mode) still hands back the same input gradients, with no weight grads
//  4. LoRA adapters on a frozen brain get exact gradients
// Zero dependencies: `node tests/gradcheck.js`
const { liftEva } = require('./load.js');
const { M, ctx } = liftEva({ float64: true, parts: ['brain'], exportNames: ['LanguageModel', 'RWKV7', 'freshBrainConfig'] });
let seed = 3; ctx.Math.random = Math.random = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
let fails = 0; const ok = (c, msg) => { console.log(`${msg}  ${c ? 'ok' : 'FAIL'}`); if (!c) fails++; };

const m = new M.LanguageModel({ vocab: 20, dim: 24, layers: 2 });            // 3 heads of 8
const e = m.engine;
// a fresh brain starts with several tensors at zero; give every tensor small random values so all of them are exercised
for (const [n, w] of Object.entries(e.p)) for (let i = 0; i < w.length; i++)
  w[i] = /ln\d?\.weight|ln_x\.weight|ln_out\.weight/.test(n) ? 1 + 0.2 * (Math.random() - 0.5) : /\.x_[a-z]$/.test(n) ? Math.random() : (Math.random() - 0.5) * (/emb|head/.test(n) ? 1 : 0.6);

// 1. identical to the engine
{ const seq = [3, 8, 14, 1, 19]; let s1 = e.getEmptyState(), s2 = m.getEmptyState(), d = 0;
  for (const t of seq) { const a = e.forward(t, s1), b = m.forward(t, s2); s1 = a.state; s2 = b.state;
    for (let i = 0; i < a.logits.length; i++) d = Math.max(d, Math.abs(a.logits[i] - b.logits[i]));
    for (let l = 0; l < s1.length; l++) for (const k of ['xa', 'S', 'xf']) for (let i = 0; i < s1[l][k].length; i++) d = Math.max(d, Math.abs(s1[l][k][i] - s2[l][k][i])); }
  ok(d === 0, `forward(word) is the engine's forward, bit for bit (max difference ${d})`); }

// 2. gradients
const vec = Float64Array.from({ length: 24 }, () => Math.random() - 0.5), cv = Float64Array.from({ length: 24 }, () => (Math.random() - 0.5) * 0.5);
const steps = [{ v: true }, { t: 4, c: true }, { t: 9, c: true }, { t: 2 }, { t: 17 }], targets = [5, 11, 0, 7, 3];
const ce = (lg, t) => { let mx = -1e9; for (const x of lg) mx = Math.max(mx, x); let s = 0; for (const x of lg) s += Math.exp(x - mx); return { L: -(lg[t] - mx - Math.log(s)), g: Float64Array.from(lg, (x, i) => Math.exp(x - mx) / s - (i === t ? 1 : 0)) }; };
const run = () => { let st = m.getEmptyState(); const acts = [];
  for (const s of steps) { const r = s.v ? m.forwardVec(vec, st) : m.forward(s.t, st, s.c ? cv : null); acts.push(r); st = r.state; } return acts; };
const loss = () => run().reduce((a, r, i) => a + ce(r.logits, targets[i]).L, 0);
function analytic() {
  m.zeroGrad(); const acts = run(), gVec = new Float64Array(24), gCv = new Float64Array(24); let gs = null;
  for (let i = acts.length - 1; i >= 0; i--) { const res = m.backward(ce(acts[i].logits, targets[i]).g, acts[i].caches, gs); gs = res.gradStatesOut;
    if (steps[i].v) for (let k = 0; k < 24; k++) gVec[k] += res.gradIn[k]; if (steps[i].c) for (let k = 0; k < 24; k++) gCv[k] += res.gradIn[k]; }
  return { gVec, gCv };
}
const eps = 1e-6;
function check(label, W, G, idx = null) {
  const I = idx || [...W.keys()]; let dot = 0, na = 0, nn = 0;
  for (const i of I) { const o = W[i]; W[i] = o + eps; const a = loss(); W[i] = o - eps; const b = loss(); W[i] = o; const num = (a - b) / (2 * eps); dot += G[i] * num; na += G[i] * G[i]; nn += num * num; }
  if (nn < 1e-18 && na < 1e-18) { console.log(`${label.padEnd(30)} (no effect on this loss)`); return; }
  const cos = dot / Math.sqrt(na * nn), ratio = Math.sqrt(na / nn), good = cos > 0.99999 && Math.abs(ratio - 1) < 1e-4; if (!good) fails++;
  console.log(`${label.padEnd(30)} cos=${cos.toFixed(6)} ratio=${ratio.toFixed(6)} ${good ? 'ok' : 'FAIL'}`);
}
const { gVec, gCv } = analytic();
check('vector through the new door', vec, gVec);
check('context vector', cv, gCv);
const pick = n => { const k = Math.min(n, 10), out = new Set(); while (out.size < k) out.add(Math.floor(Math.random() * n)); return [...out]; };
for (const name of Object.keys(e.p)) {
  if (/^blocks\.0\.att\.v[012]$/.test(name)) continue;          // layer 0 has no value residual (official math never reads these)
  check(name, e.p[name], e.g[name], pick(e.p[name].length));
}

// 3. frozen (pretrained mode): same input gradients, no weight gradients needed
{ const before = analytic(); e.frozen = true; const saved = e.g; e.g = {};
  let d = 0; const after = analytic(); for (let k = 0; k < 24; k++) d = Math.max(d, Math.abs(after.gVec[k] - before.gVec[k]), Math.abs(after.gCv[k] - before.gCv[k]));
  ok(d < 1e-12, `frozen brain hands back the same input gradients (max difference ${d.toExponential(1)})`);
  e.frozen = false; e.g = saved; }

// 4. LoRA on a frozen brain
{ e.injectLoRA(2, 4); for (const a of Object.values(e.lora)) for (let i = 0; i < a.B.length; i++) a.B[i] = (Math.random() - 0.5) * 0.3;
  analytic(); const [name, a] = Object.entries(e.lora)[2];
  check(`LoRA A on ${name}`, a.A, a.gA); check(`LoRA B on ${name}`, a.B, a.gB); }

console.log(fails ? `\n${fails} FAILED` : '\nALL OK — the brain is the engine, and its gradients are exact');
process.exit(fails ? 1 : 0);
