// Lifts the pieces of evangelion.html that the headless tests need, straight out of the page,
// and runs them in a sandbox. Zero dependencies. FLOAT64=true makes every Float32Array a Float64Array,
// so finite-difference checks are exact to ~1e-9.
const fs = require('fs'), path = require('path'), vm = require('vm');
function liftEva({ float64 = false, parts = ['config', 'optim', 'brain', 'senses', 'trainer'], exportNames, file } = {}) {
  const src = fs.readFileSync(file || path.join(__dirname, '..', process.env.MODEL_FILE || 'evangelion.html'), 'utf8');
  const at = s => { const i = src.indexOf(s); if (i < 0) throw new Error('marker not found: ' + s); return i; };
  const cut = (a, b) => { const i = at(a), j = src.indexOf(b, i + a.length); if (j < 0) throw new Error('end marker not found after ' + a); return src.slice(i, j); };
  const sense0 = src.lastIndexOf('/* ╔', at('SENSES v3 — eyes and ears'));
  const P = {
    config: () => cut('const CONFIG = {', '/* ╔'),
    optim: () => src.slice(at('// 2026-12-26: both optimizers'), at('// ==== RWKV7 ENGINE')),
    brain: () => src.slice(at('// ==== RWKV7 ENGINE'), at('// ==== END EVA BRAIN ====')),
    senses: () => src.slice(sense0, src.indexOf('/* ╔', sense0 + 10)),
    trainer: () => cut('class Trainer {', '/* ╔'),
  };
  const code = parts.map(p => P[p]()).join('\n') + `\nthis.M = { ${exportNames.join(', ')} };`;
  const noop = () => 0;
  const ctx = { setInterval: noop, clearInterval: noop, setTimeout, document: undefined, Math, Array, Object, console, Promise, JSON, Number, String, Error, Map, Symbol, BigInt,
    TextDecoder, TextEncoder, DataView, Uint8Array, Uint16Array, Uint32Array, Int8Array, Int32Array, Float64Array,
    Float32Array: float64 ? Float64Array : Float32Array, yieldToMain: async () => {} };
  vm.createContext(ctx); vm.runInContext(code, ctx);
  return { M: ctx.M, ctx };
}
module.exports = { liftEva };
