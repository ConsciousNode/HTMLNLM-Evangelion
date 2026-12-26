// A real pretrained RWKV-7 inside Eva's brain: does it talk, how fast is it, and does the senses' path
// (a vector through the new door, gradient back, brain frozen) work at full size?
// usage: node tests/pretrained.js path/to/rwkv7-g1d-0.1b.pth   (official file from huggingface.co/BlinkDL/rwkv7-g1)
const fs = require('fs');
const { liftEva } = require('./load.js');
const { M } = liftEva({ parts: ['brain'], exportNames: ['LanguageModel', 'loadRWKV7FromBuffer', 'RWKVWorldTokenizer', 'brainFingerprint'] });
const file = process.argv[2]; if (!file) { console.log('usage: node tests/pretrained.js MODEL.pth'); process.exit(2); }
const buf = fs.readFileSync(file), ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length);
let t0 = Date.now();
const { model: engine, cfg, nParams, report } = M.loadRWKV7FromBuffer(ab, file, { inference: true });
engine.frozen = true; engine.g = {};
const brain = new M.LanguageModel(null, engine, { tokenizer: 'world', pretrained: true });
console.log(`loaded ${file.split('/').pop()}: ${cfg.dim}D × ${cfg.numLayers}L, ${(nParams / 1e6).toFixed(1)}M parameters, ${report.format}, in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
const vocab = JSON.parse(fs.readFileSync(require('path').join(__dirname, '..', 'engine', 'rwkv_world_vocab.json'), 'utf8')).tokens;
const tok = new M.RWKVWorldTokenizer(vocab);
const prompt = 'User: What is the capital of France?\n\nAssistant:';
let st = brain.getEmptyState(), r = null; t0 = Date.now();
const ids = Array.from(tok.encode(prompt));
for (const id of ids) { r = brain.forward(id, st); st = r.state; }
const tPrompt = (Date.now() - t0) / ids.length; const out = []; t0 = Date.now();
for (let i = 0; i < 24; i++) { let b = 0; for (let j = 1; j < r.logits.length; j++) if (r.logits[j] > r.logits[b]) b = j; if (b === 0) break; out.push(b); r = brain.forward(b, st); st = r.state; }
console.log(`says: ${JSON.stringify(prompt + tok.decode(out))}`);
console.log(`forward: ${tPrompt.toFixed(0)} ms per token (prompt), ${((Date.now() - t0) / out.length).toFixed(0)} ms per token (generating)`);
// the senses' path at full size: 16 vectors through the door, a short caption, full BPTT back to the vectors
const C = cfg.dim, vecs = Array.from({ length: 16 }, () => Float32Array.from({ length: C }, () => Math.random() - 0.5)), cap = Array.from(tok.encode(' a red ball on the left.'));
t0 = Date.now(); st = brain.getEmptyState(); const acts = [];
for (let i = 0; i < 16 + cap.length - 1; i++) { const x = i < 16 ? brain.forwardVec(vecs[i], st) : brain.forward(cap[i - 16], st); acts.push(x); st = x.state; }
const tf = Date.now() - t0; t0 = Date.now(); let gs = null, gn = 0;
for (let i = acts.length - 1; i >= 0; i--) {
  const g = new Float32Array(cfg.vocabSize);
  if (i >= 15) { const lg = acts[i].logits; let mx = -1e9; for (const x of lg) mx = Math.max(mx, x); let s = 0; for (let j = 0; j < lg.length; j++) { g[j] = Math.exp(lg[j] - mx); s += g[j]; } for (let j = 0; j < g.length; j++) g[j] /= s; g[cap[i - 15]] -= 1; }
  const res = brain.backward(g, acts[i].caches, gs); gs = res.gradStatesOut; if (i < 16) for (const v of res.gradIn) gn += v * v;
}
console.log(`one picture-and-caption training example (${acts.length} steps): forward ${(tf / 1000).toFixed(1)}s, backward ${((Date.now() - t0) / 1000).toFixed(1)}s; gradient reaches the picture (|g| = ${Math.sqrt(gn).toExponential(2)}), brain stays frozen`);
