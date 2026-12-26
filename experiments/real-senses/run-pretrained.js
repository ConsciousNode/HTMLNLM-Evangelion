// Real pictures and real speech on BlinkDL's pretrained RWKV-7, frozen; only the senses train. See PROTOCOL-pretrained.md.
// usage: node experiments/real-senses/run-pretrained.js TASK DATA_DIR MODEL.pth [minutes=70]     TASK: cat-dog | words
// Data loading and features are the same as run.js (copied from it, 2026-12-26).
const fs = require('fs'), path = require('path'), crypto = require('crypto');
const { liftEva } = require('../../tests/load.js');
const { M, ctx } = liftEva({ parts: ['brain', 'senses', 'trainer'], exportNames: ['LanguageModel', 'SenseAdapter', 'SenseFeatures', 'SENSE_SPEC', 'Trainer', 'loadRWKV7FromBuffer', 'RWKVWorldTokenizer'] });
const [TASK, DIR, MODEL, MINUTES = '60'] = process.argv.slice(2);
if (!['cat-dog', 'words'].includes(TASK) || !DIR || !MODEL) { console.log('usage: node run-pretrained.js cat-dog|words DATA_DIR MODEL.pth [minutes]'); process.exit(2); }
const SEED = 1; let seed = SEED; ctx.Math.random = Math.random = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };
const pick = (() => { let a = (SEED * 2654435761) | 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; })();
const meta = JSON.parse(fs.readFileSync(path.join(DIR, 'meta.json'))), sha = f => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex').slice(0, 16);
let classes, train, test, modality, files;
if (TASK === 'words') {
  modality = 'audio'; files = ['sc-train.f32', 'sc-train.lab', 'sc-test.f32', 'sc-test.lab'];
  classes = meta.words.map(w => ({ name: w, text: `${w}.` }));
  const load = s => { const x = fs.readFileSync(path.join(DIR, `sc-${s}.f32`)), l = fs.readFileSync(path.join(DIR, `sc-${s}.lab`)), f = new Float32Array(x.buffer, x.byteOffset, x.length / 4);
    return Array.from(l, (y, i) => ({ raw: f.subarray(i * 16000, (i + 1) * 16000), y })); };
  train = load('train'); const te = load('test'); test = classes.flatMap((_, c) => te.filter(it => it.y === c).slice(0, 10));
} else {
  modality = 'vision'; files = ['cifar-train.rgb', 'cifar-train.lab', 'cifar-test.rgb', 'cifar-test.lab'];
  const load = s => { const x = fs.readFileSync(path.join(DIR, `cifar-${s}.rgb`)), l = fs.readFileSync(path.join(DIR, `cifar-${s}.lab`)); return Array.from(l, (y, i) => ({ raw: x.subarray(i * 3072, (i + 1) * 3072), y })); };
  const keep = [3, 5];
  classes = keep.map(k => { const n = meta.cifar_classes[k]; return { name: n, k, text: `a ${n}.` }; });
  const relabel = it => ({ raw: it.raw, y: keep.indexOf(it.y) });
  train = load('train').filter(it => keep.includes(it.y)).map(relabel);
  const te = load('test').filter(it => keep.includes(it.y)).map(relabel);
  test = [0, 1].flatMap(c => te.filter(it => it.y === c).slice(0, 50));
}
const toRGBA = rgb => { const d = new Uint8Array(32 * 32 * 4); for (let i = 0; i < 1024; i++) { d[i * 4] = rgb[i * 3]; d[i * 4 + 1] = rgb[i * 3 + 1]; d[i * 4 + 2] = rgb[i * 3 + 2]; d[i * 4 + 3] = 255; } return { data: d, width: 32, height: 32 }; };
let filters = null;
if (modality === 'vision') { const imgs = []; for (let n = 0; n < 2000; n++) imgs.push(M.SenseFeatures.image32(toRGBA(train[Math.floor(pick() * train.length)].raw))); filters = M.SenseFeatures.learnEyeFilters(imgs); }
if (process.env.SMOKE) test = test.filter((_, i) => i % 25 === 0);   // smoke test only, never for results
const featurize = it => modality === 'vision' ? M.SenseFeatures.imageTokens(M.SenseFeatures.image32(toRGBA(it.raw)), filters) : M.SenseFeatures.audioTokens(it.raw, 16000);

// ── the pretrained brain, frozen ───────────────────────────────────────
const buf = fs.readFileSync(MODEL), { model: engine, cfg } = M.loadRWKV7FromBuffer(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length), MODEL, { inference: true });
engine.frozen = true; engine.g = {};
const model = new M.LanguageModel(null, engine, { tokenizer: 'world', pretrained: true });
const tok = new M.RWKVWorldTokenizer(JSON.parse(fs.readFileSync(path.join(__dirname, '../../engine/rwkv_world_vocab.json'), 'utf8')).tokens);
const caps = classes.map(c => Array.from(tok.encode(c.text)));
const adapter = new M.SenseAdapter(modality, M.SENSE_SPEC[modality], cfg.dim), tr = new M.Trainer(model, null), ALR = 0.003;
console.log(`${TASK}: brain ${cfg.dim}D × ${cfg.numLayers}L frozen; captions ${JSON.stringify(caps)}; training for ${MINUTES} min`);
const t0 = Date.now(), budget = Number(MINUTES) * 60000; let steps = 0, lossAcc = 0;
while (Date.now() - t0 < budget) {
  const it = train[Math.floor(pick() * train.length)];
  lossAcc += tr.trainPaired(adapter, featurize(it), caps[it.y]); adapter.step(ALR); steps++;
  if (steps % 25 === 0) { console.log(`${TASK}: step ${steps}, caption loss ${(lossAcc / 25).toFixed(3)}  ${((Date.now() - t0) / 60000).toFixed(1)} min`); lossAcc = 0; }
}
const tTrain = (Date.now() - t0) / 1000;
console.log(`${TASK}: trained ${steps} steps in ${(tTrain / 60).toFixed(1)} min; testing on ${test.length}`);
// ── test: read the sense once, then score every caption from that state ──
const lse = lg => { let mx = -1e9; for (const x of lg) mx = Math.max(mx, x); let s = 0; for (const x of lg) s += Math.exp(x - mx); return mx + Math.log(s); };
let rightSum = 0, rightMean = 0, exact = 0; const conf = classes.map(() => classes.map(() => 0)), said = [];
for (const [n, it] of test.entries()) {
  const f = featurize(it), pre = adapter.prefix(f), cv = adapter.context(f); let st = model.getEmptyState(), r;
  pre.forEach((v, i) => { r = model.forwardVec(v, st, i === pre.length - 1); st = r.state; });
  const r0 = r, st0 = st, tot = [], mean = [];
  for (const c of caps) { let s = model.cloneState(st0), lg = r0.logits, L = 0;
    for (let t = 0; t < c.length; t++) { L += lse(lg) - lg[c[t]]; if (t < c.length - 1) { const x = model.forward(c[t], s, cv); s = x.state; lg = x.logits; } }
    tot.push(L); mean.push(L / c.length); }
  const best = a => a.indexOf(Math.min(...a)), bs = best(tot), bm = best(mean);
  rightSum += bs === it.y; rightMean += bm === it.y; conf[it.y][bs]++;
  let s = model.cloneState(st0), lg = r0.logits, out = [];
  for (let i = 0; i < 12; i++) { let g = 0; for (let j = 1; j < lg.length; j++) if (lg[j] > lg[g]) g = j; if (g === 0) break; out.push(g); if (tok.decode(out).includes('.')) break; const x = model.forward(g, s, cv); s = x.state; lg = x.logits; }
  const text = tok.decode(out); exact += text.trim() === classes[it.y].text; if (n % 20 === 0) said.push({ truth: classes[it.y].text, said: text });
  if ((n + 1) % 50 === 0) console.log(`${TASK}: tested ${n + 1}/${test.length}`);
}
const wilson = (k, n) => { const z = 1.96, p = k / n, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [c - h, c + h]; };
const res = { task: TASK, seed: SEED, brain: 'rwkv7-g1d-0.1b', brain_sha256: crypto.createHash('sha256').update(buf).digest('hex').slice(0, 16), frozen: true,
  minutes: Number(MINUTES), steps, adapter_lr: ALR, n_test: test.length, chance: 1 / classes.length,
  posthoc_picks_right_total_prob: rightSum / test.length, posthoc_ci95: wilson(rightSum, test.length), picks_right: rightMean / test.length, picks_right_ci95: wilson(rightMean, test.length),
  says_exactly: exact / test.length, posthoc_confusion: conf, classes: classes.map(c => c.name), examples_said: said, probe_features: null, probe_raw_pixels: null,
  code: { page: crypto.createHash('sha256').update(fs.readFileSync(path.join(__dirname, '../../evangelion.html'))).digest('hex').slice(0, 16), run: crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex').slice(0, 16) },
  data: Object.fromEntries(files.map(f => [f, sha(path.join(DIR, f))])), at: new Date().toISOString() };
if (!process.env.SMOKE) fs.appendFileSync(path.join(__dirname, 'results.jsonl'), JSON.stringify(res) + '\n');
console.log(JSON.stringify({ task: TASK, steps, whole_caption: res.posthoc_picks_right_total_prob, ci: res.posthoc_ci95.map(x => +x.toFixed(3)), mean: res.picks_right, exact: res.says_exactly, said: said.slice(0, 5) }));
