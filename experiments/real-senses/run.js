// Real pictures and real speech through Eva's senses and a fresh real RWKV-7 brain. See PROTOCOL.md.
// usage: node experiments/real-senses/run.js TASK DATA_DIR [seed=1] [steps=4000]      TASK: cat-dog | cifar10 | words
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const { liftEva } = require('../../tests/load.js');
const { M, ctx } = liftEva({ exportNames: ['LanguageModel', 'SenseAdapter', 'SenseFeatures', 'SENSE_SPEC', 'Trainer', 'AdamOptimizer', 'CONFIG'] });
const [TASK, DIR, SEED = '1', STEPS = '4000'] = process.argv.slice(2);
if (!['cat-dog', 'cifar10', 'words'].includes(TASK) || !DIR) { console.log('usage: node run.js cat-dog|cifar10|words DATA_DIR [seed] [steps]'); process.exit(2); }
let seed = Number(SEED); ctx.Math.random = Math.random = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
const pick = (() => { let a = (Number(SEED) * 2654435761) | 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })();
const meta = JSON.parse(fs.readFileSync(path.join(DIR, 'meta.json'))), sha = f => crypto.createHash('sha256').update(fs.readFileSync(path.join(DIR, f))).digest('hex').slice(0, 16);

// ── data ───────────────────────────────────────────────────────────────
let classes, train, test, modality, files;
if (TASK === 'words') {
  modality = 'audio'; files = ['sc-train.f32', 'sc-train.lab', 'sc-test.f32', 'sc-test.lab'];
  classes = meta.words.map(w => ({ name: w, text: `${w}.` }));
  const load = s => { const x = fs.readFileSync(path.join(DIR, `sc-${s}.f32`)), l = fs.readFileSync(path.join(DIR, `sc-${s}.lab`)), f = new Float32Array(x.buffer, x.byteOffset, x.length / 4);
    return Array.from(l, (y, i) => ({ raw: f.subarray(i * 16000, (i + 1) * 16000), y })); };
  train = load('train'); test = load('test');
} else {
  modality = 'vision'; files = ['cifar-train.rgb', 'cifar-train.lab', 'cifar-test.rgb', 'cifar-test.lab'];
  const load = s => { const x = fs.readFileSync(path.join(DIR, `cifar-${s}.rgb`)), l = fs.readFileSync(path.join(DIR, `cifar-${s}.lab`)); return Array.from(l, (y, i) => ({ raw: x.subarray(i * 3072, (i + 1) * 3072), y })); };
  const keep = TASK === 'cat-dog' ? [3, 5] : [...Array(10).keys()];
  classes = keep.map(k => { const n = meta.cifar_classes[k]; return { name: n, k, text: `${/^[aeiou]/.test(n) ? 'an' : 'a'} ${n}.` }; });
  const relabel = it => ({ raw: it.raw, y: keep.indexOf(it.y) });
  train = load('train').filter(it => keep.includes(it.y)).map(relabel);
  const te = load('test').filter(it => keep.includes(it.y)).map(relabel);
  test = TASK === 'cat-dog' ? te : keep.flatMap((_, c) => te.filter(it => it.y === c).slice(0, 100));
}
const toRGBA = rgb => { const d = new Uint8Array(32 * 32 * 4); for (let i = 0; i < 1024; i++) { d[i * 4] = rgb[i * 3]; d[i * 4 + 1] = rgb[i * 3 + 1]; d[i * 4 + 2] = rgb[i * 3 + 2]; d[i * 4 + 3] = 255; } return { data: d, width: 32, height: 32 }; };
let filters = null;
if (modality === 'vision') { const imgs = []; for (let n = 0; n < 2000; n++) imgs.push(M.SenseFeatures.image32(toRGBA(train[Math.floor(pick() * train.length)].raw))); filters = M.SenseFeatures.learnEyeFilters(imgs); }
const featurize = it => modality === 'vision' ? M.SenseFeatures.imageTokens(M.SenseFeatures.image32(toRGBA(it.raw)), filters) : M.SenseFeatures.audioTokens(it.raw, 16000);

// ── model ──────────────────────────────────────────────────────────────
const dim = 64, enc = t => Array.from(new TextEncoder().encode(t));
const model = new M.LanguageModel({ vocab: 256, dim, layers: 2 }), adapter = new M.SenseAdapter(modality, M.SENSE_SPEC[modality], dim);
const lr = 0.01, opt = new M.AdamOptimizer(lr), tr = new M.Trainer(model, opt), caps = classes.map(c => enc(c.text));
const t0 = Date.now();
(async () => {
  for (let s = 1; s <= Number(STEPS); s++) {
    const it = train[Math.floor(pick() * train.length)];
    tr.trainPaired(adapter, featurize(it), caps[it.y]);
    await opt.step(model); model.zeroGrad(); adapter.step(lr * 0.1);
    if (s % 1000 === 0) console.log(`${TASK} seed ${SEED}: step ${s}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  }
  const tTrain = (Date.now() - t0) / 1000; console.log(`trained in ${tTrain.toFixed(0)}s; testing on ${test.length}`);
  // ── measures on the test side ────────────────────────────────────────
  let right = 0, rightSum = 0, exact = 0; const conf = classes.map(() => classes.map(() => 0)), confSum = classes.map(() => classes.map(() => 0)), testFeats = [];
  for (const it of test) {
    const f = featurize(it); testFeats.push(f);
    const losses = caps.map(c => tr.captionLoss(adapter, f, c)); let b = 0; losses.forEach((x, j) => { if (x < losses[b]) b = j; });
    right += b === it.y; conf[it.y][b]++;
    // ADDED AFTER SEEING RESULTS (DEVIATIONS.md #2): the whole caption's probability (summed loss), fair across caption lengths
    let bs = 0; losses.forEach((x, j) => { if (x * caps[j].length < losses[bs] * caps[bs].length) bs = j; }); rightSum += bs === it.y; confSum[it.y][bs]++;
    const pre = adapter.prefix(f), cv = adapter.context(f); let st = model.getEmptyState(), r, out = [];
    for (const v of pre) { r = model.forwardVec(v, st); st = r.state; }
    for (let i = 0; i < 20; i++) { let g = 0; for (let j = 1; j < 256; j++) if (r.logits[j] > r.logits[g]) g = j; out.push(g); if (g === 46) break; r = model.forward(g, st, cv); st = r.state; }
    exact += new TextDecoder().decode(Uint8Array.from(out)) === classes[it.y].text;
  }
  // ── linear probes (same split; train side capped at 5,000 random items for time: see DEVIATIONS.md) ──
  const vec = f => { const o = [...f.pooled]; if (f.T === 16) o.push(...f.seq); else for (let k = 0; k < 16; k++) { const t = Math.min(f.T - 1, Math.floor(k * f.T / 16)); for (let i = 0; i < f.Fp; i++) o.push(f.seq[t * f.Fp + i]); } return Float64Array.from(o); };
  const probeTrain = []; for (let n = 0; n < Math.min(5000, train.length); n++) probeTrain.push(train[Math.floor(pick() * train.length)]);
  const probe = (Xtr, ytr, Xte, yte) => {
    const D = Xtr[0].length, K = classes.length, mu = new Float64Array(D), sd = new Float64Array(D);
    for (const x of Xtr) for (let i = 0; i < D; i++) mu[i] += x[i] / Xtr.length;
    for (const x of Xtr) for (let i = 0; i < D; i++) sd[i] += (x[i] - mu[i]) ** 2 / Xtr.length;
    for (let i = 0; i < D; i++) sd[i] = Math.sqrt(sd[i]) + 1e-6;
    const z = X => X.map(x => Float64Array.from(x, (v, i) => (v - mu[i]) / sd[i])), A = z(Xtr), B = z(Xte);
    const W = new Float64Array(K * (D + 1)), m = new Float64Array(W.length), v = new Float64Array(W.length);
    for (let it = 1; it <= 300; it++) { const G = new Float64Array(W.length);
      for (let n = 0; n < A.length; n++) { const x = A[n], p = new Float64Array(K); let mx = -1e9;
        for (let k = 0; k < K; k++) { let s = W[k * (D + 1) + D]; for (let i = 0; i < D; i++) s += W[k * (D + 1) + i] * x[i]; p[k] = s; mx = Math.max(mx, s); }
        let S = 0; for (let k = 0; k < K; k++) { p[k] = Math.exp(p[k] - mx); S += p[k]; }
        for (let k = 0; k < K; k++) { const g = (p[k] / S - (k === ytr[n] ? 1 : 0)) / A.length; for (let i = 0; i < D; i++) G[k * (D + 1) + i] += g * x[i]; G[k * (D + 1) + D] += g; } }
      for (let j = 0; j < W.length; j++) { const g = G[j] + 1e-3 * W[j]; m[j] = 0.9 * m[j] + 0.1 * g; v[j] = 0.999 * v[j] + 0.001 * g * g; W[j] -= 0.01 * (m[j] / (1 - 0.9 ** it)) / (Math.sqrt(v[j] / (1 - 0.999 ** it)) + 1e-8); } }
    let ok = 0; B.forEach((x, n) => { let b = 0, bs = -1e9; for (let k = 0; k < K; k++) { let s = W[k * (D + 1) + D]; for (let i = 0; i < D; i++) s += W[k * (D + 1) + i] * x[i]; if (s > bs) { bs = s; b = k; } } ok += b === yte[n]; });
    return ok / B.length;
  };
  console.log(`tested: picks ${(right / test.length).toFixed(3)}, exact ${(exact / test.length).toFixed(3)}  ${((Date.now() - t0) / 1000).toFixed(0)}s; probes next`);
  const yTr = probeTrain.map(i => i.y), yTe = test.map(i => i.y);
  const probeFeat = probe(probeTrain.map(i => vec(featurize(i))), yTr, testFeats.map(vec), yTe);
  const probeRaw = modality === 'vision' ? probe(probeTrain.map(i => Float64Array.from(i.raw)), yTr, test.map(i => Float64Array.from(i.raw)), yTe) : null;
  const wilson = (k, n) => { const z = 1.96, p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [c - h, c + h]; };
  const res = { task: TASK, seed: Number(SEED), steps: Number(STEPS), dim, layers: 2, n_test: test.length, chance: 1 / classes.length,
    picks_right: right / test.length, picks_right_ci95: wilson(right, test.length), posthoc_picks_right_total_prob: rightSum / test.length, posthoc_ci95: wilson(rightSum, test.length), posthoc_confusion: confSum, says_exactly: exact / test.length,
    probe_features: probeFeat, probe_raw_pixels: probeRaw, probe_train_items: probeTrain.length, confusion: conf, classes: classes.map(c => c.name),
    train_seconds: Math.round(tTrain), code: { page: crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, '../../evangelion.html'))).digest('hex').slice(0, 16), run: crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex').slice(0, 16) },
    data: Object.fromEntries(files.map(f => [f, sha(f)])), at: new Date().toISOString() };
  fs.appendFileSync(path.join(__dirname, 'results.jsonl'), JSON.stringify(res) + '\n');
  console.log(JSON.stringify({ task: TASK, seed: res.seed, picks_right: res.picks_right.toFixed(3), posthoc_total_prob: res.posthoc_picks_right_total_prob.toFixed(3), ci: res.picks_right_ci95.map(x => x.toFixed(3)), chance: res.chance, says_exactly: res.says_exactly.toFixed(3), probe_features: probeFeat.toFixed(3), probe_raw: probeRaw && probeRaw.toFixed(3) }));
})().catch(e => { console.error('ERR', e); process.exit(1); });
