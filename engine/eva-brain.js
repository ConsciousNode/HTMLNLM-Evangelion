/* ╔══════════════════════════════════════════════════════════════════╗
   ║   EVA'S BRAIN — real RWKV-7 (x070)  · 2026-12-26 · Kehai Interim  ║
   ║                                                                    ║
   ║  The RWKV7 ENGINE block above is HTMLNLM's engine/rwkv7-engine.js, ║
   ║  embedded verbatim by tools/embed-engine.py. tests/engine-ref.js   ║
   ║  checks it against BlinkDL's official math (pip package `rwkv`).   ║
   ║                                                                    ║
   ║  This class gives the engine the interface the rest of Eva was     ║
   ║  written against, plus one door the engine doesn't have: a VECTOR  ║
   ║  in place of a word, with its gradient handed back (the senses).   ║
   ║  Eva can start from a fresh brain of any size, or from a real      ║
   ║  pretrained RWKV-7 file (.pth / .safetensors / .gguf).             ║
   ║                                                                    ║
   ║  Replaces Phases 1–7's home-made block, which had one number of    ║
   ║  memory per channel, a running denominator, PoST and ternary       ║
   ║  weights (last in commit a6112e7).                                 ║
   ╚══════════════════════════════════════════════════════════════════╝ */

// A fresh brain's shape. Official models use 64-wide heads; small dims get smaller heads so they still divide.
function freshBrainConfig(vocab, dim, layers) {
  const head = [64, 32, 16, 8].find(n => dim % n === 0) || dim;
  return { vocabSize: vocab, dim, numLayers: layers, headSize: head, dimFFN: 4 * dim,
    dDecay: Math.max(8, Math.min(64, dim >> 1)), dAAA: Math.max(8, Math.min(64, dim >> 1)),
    dMV: Math.max(4, Math.min(32, dim >> 2)), dGate: Math.max(8, Math.min(128, dim)) };
}
function brainParamCount(c) {
  const C = c.dim, L = c.numLayers, V = c.vocabSize, FF = c.dimFFN;
  const layer = 4 * C * C + 2 * C * FF + 2 * C * c.dDecay + 2 * C * c.dAAA + 2 * C * c.dGate + 2 * C * c.dMV + 16 * C;
  return 2 * V * C + L * layer + 4 * C;
}

class LanguageModel {
  /**
   * @param {object} cfg    { vocab, dim, layers } for a fresh brain (ignored when `engine` is given)
   * @param {RWKV7}  engine a loaded RWKV7 (pretrained); its weights are frozen and the senses train around it
   * @param {object} meta   { tokenizer: 'bpe' | 'world', source: { fileName, nParams, fingerprint }, pretrained }
   */
  constructor(cfg, engine = null, meta = {}) {
    this.engine = engine || new RWKV7(freshBrainConfig(cfg.vocab, cfg.dim, cfg.layers), { Float: cfg.Float });
    const e = this.engine.cfg;
    this.cfg = { vocab: e.vocabSize, dim: e.dim, layers: e.numLayers, version: 'rwkv7-x070', engine: e,
      pretrained: meta.pretrained !== undefined ? !!meta.pretrained : !!engine, tokenizer: meta.tokenizer || (cfg && cfg.tokenizer) || 'bpe', source: meta.source || null };
    this.blocks = Array.from({ length: e.numLayers }, (_, l) => ({ layer: l }));   // only its length is used outside
  }
  get frozen() { return this.engine.frozen; }
  get embedding() { return this.engine.p['emb.weight']; }
  get head() { return { weight: this.engine.p['head.weight'] }; }
  getEmptyState() { return this.engine.getEmptyState(); }
  cloneState(st) { return this.engine.cloneState(st); }

  // A word. ctxVec (Senses): a sense's context vector, added to the word's embedding while the sense is present.
  forward(tokenId, state, ctxVec = null) {
    const C = this.cfg.dim, E = this.engine.p['emb.weight'];
    const id = (tokenId >= 0 && tokenId < this.cfg.vocab) ? tokenId : 0;
    const row = E.isQ ? E.row(id) : E.subarray(id * C, id * C + C), x = new this.engine.Float(C);
    for (let i = 0; i < C; i++) x[i] = ctxVec ? row[i] + ctxVec[i] : row[i];
    return this._forwardX(x, state, id);
  }
  // A vector that lives in embedding space instead of a word. backward() returns its gradient as gradIn.
  // needLogits = false skips the output head (logits come back null): reading a sense, only its last
  // token's guess at the next word is ever used, and on a 65,536-word vocabulary the head is the biggest matrix.
  forwardVec(vec, state, needLogits = true) {
    const x = new this.engine.Float(this.cfg.dim);
    for (let i = 0; i < x.length; i++) x[i] = vec[i];
    return this._forwardX(x, state, -1, needLogits);
  }

  // RWKV7.forward() from ln0 on, line for line; tests/brain.js checks the logits are identical.
  _forwardX(e, state, tokenId, needLogits = true) {
    const m = this.engine;
    const ln0 = m._ln(e, 'blocks.0.ln0.weight', 'blocks.0.ln0.bias');
    let x = ln0.y, vFirst = null; const layers = [], newState = [];
    for (let l = 0; l < m.L; l++) {
      const b = `blocks.${l}.`, st = state[l];
      const l1 = m._ln(x, b + 'ln1.weight', b + 'ln1.bias');
      const tm = m._tmix(l, l1.y, st.xa, vFirst, st.S); vFirst = tm.vFirst;
      const x1 = x.map((v, i) => v + tm.out[i]);
      const l2 = m._ln(x1, b + 'ln2.weight', b + 'ln2.bias');
      const cm = m._cmix(l, l2.y, st.xf);
      x = x1.map((v, i) => v + cm.out[i]);
      layers.push({ l1: l1.c, tm: tm.c, l2: l2.c, cm: cm.c });
      newState.push({ xa: l1.y, S: tm.S, xf: l2.y });
    }
    const lo = m._ln(x, 'ln_out.weight', 'ln_out.bias');
    const logits = needLogits ? m._lin('head.weight', lo.y) : null;
    return { logits, state: newState, caches: { tokenId, ln0: ln0.c, layers, lo: lo.c, xo: lo.y } };
  }

  /**
   * RWKV7.backward(), line for line, except that it also RETURNS the gradient at the input vector (gradIn)
   * and only adds it to the embedding when the input was a word.
   * gradOut: dL/dlogits, or null when this step's logits played no part in the loss.
   * gradStatesIn: dL/d(state this step produced), [{ xa, S, xf }] per layer, or null.
   * @returns {{ gradIn, gradStatesOut }} gradStatesOut is dL/d(state this step consumed), for the step before.
   */
  backward(gradOut, caches, gradStatesIn = null) {
    const m = this.engine, F = m.Float, C = m.C;
    const gState = gradStatesIn && gradStatesIn[0] && gradStatesIn[0].S ? gradStatesIn : null;
    let gx = gradOut ? m._lnBack(m._linBack('head.weight', caches.xo, gradOut), caches.lo) : new F(C);
    const gvFirst = new F(C), out = new Array(m.L);
    for (let l = m.L - 1; l >= 0; l--) {
      const lc = caches.layers[l], gs = gState ? gState[l] : null;
      const cm = m._cmixBack(lc.cm, gx);
      const ga2 = cm.gx; if (gs) for (let i = 0; i < C; i++) ga2[i] += gs.xf[i];
      const gx1 = m._lnBack(ga2, lc.l2); for (let i = 0; i < C; i++) gx1[i] += gx[i];
      const tm = m._tmixBack(lc.tm, gx1, gs ? gs.S : null, gvFirst);
      const ga1 = tm.gx; if (gs) for (let i = 0; i < C; i++) ga1[i] += gs.xa[i];
      const gx0 = m._lnBack(ga1, lc.l1); for (let i = 0; i < C; i++) gx0[i] += gx1[i];
      gx = gx0;
      out[l] = { xa: tm.gxp, S: tm.gS0, xf: cm.gxp };
    }
    const ge = m._lnBack(gx, caches.ln0);
    if (caches.tokenId >= 0 && !m.frozen) { const G = m.g['emb.weight'], o = caches.tokenId * C; for (let i = 0; i < C; i++) G[o + i] += ge[i]; }
    return { gradIn: ge, gradStatesOut: out };
  }

  zeroGrad() { this.engine.zeroGrad(); }
  embStep() {}                                   // the optimizers step every tensor now, the embedding included
  trainable() { return this.engine.trainable(); }
  getLinearLayers() { return this.trainable(); }  // older callers only read .weight
  paramCount() { return Object.values(this.engine.p).reduce((a, w) => a + w.length, 0); }
}

// One vector per channel summarizing the brain's state, for the mood / RIFT visuals:
// the mean of each row of the last layer's memory matrices. (It was state[0].num in the old brain.)
function brainVec(state) {
  if (!state || !state.length) return null;
  const s = state[state.length - 1], C = s.xa.length, N = s.S.length / C, H = C / N, out = new Float32Array(C);  // S is H·N·N, C = H·N
  for (let h = 0; h < H; h++) for (let i = 0; i < N; i++) { let a = 0; const o = h * N * N + i * N; for (let j = 0; j < N; j++) a += s.S[o + j]; out[h * N + i] = a / N; }
  return out;
}

// The World tokenizer that official RWKV models speak, from the vocab embedded in this page.
let _worldTok = null;
function worldTokenizer() {
  if (!_worldTok) {
    const t = new RWKVWorldTokenizer(JSON.parse(document.getElementById('rwkv-world-vocab').textContent).tokens);
    _worldTok = { world: true, trained: true, size: t.size, vocab: null, merges: null,
      encode: s => Array.from(t.encode(s)), decode: ids => t.decode(Array.from(ids)), train: async () => {} };
  }
  return _worldTok;
}

// Identifies a loaded pretrained brain, so a save of its senses and LoRA goes back on the same one.
function brainFingerprint(engine) {
  const a = engine.p['ln_out.weight'], b = engine.p['blocks.0.att.w0'];
  let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * (i + 1) + b[i] * (i + 7);
  return `${engine.cfg.dim}x${engine.cfg.numLayers}:${s.toFixed(5)}`;
}
