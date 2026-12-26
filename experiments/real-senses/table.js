// Builds the results table in Markdown from results.jsonl (the latest run of each task and seed). Never typed by hand.
// usage: node experiments/real-senses/table.js
const fs = require('fs'), path = require('path');
const rows = new Map();
for (const l of fs.readFileSync(path.join(__dirname, 'results.jsonl'), 'utf8').split('\n').filter(Boolean)) { const r = JSON.parse(l); rows.set(`${r.task}/${r.seed}`, r); }
const pct = x => x == null ? '—' : `${(100 * x).toFixed(1)}%`, ci = c => `${(100 * c[0]).toFixed(0)}–${(100 * c[1]).toFixed(0)}%`;
const name = { 'cat-dog': 'cat or dog (CIFAR-10)', cifar10: 'ten kinds of photo (CIFAR-10)', words: 'ten spoken words, unseen speakers' };
console.log('| Task | chance | picks right caption (committed: mean loss per byte) | picks right caption (added: whole caption) | says it exactly | linear probe, her features | linear probe, raw pixels |');
console.log('|---|---|---|---|---|---|---|');
for (const r of [...rows.values()].sort((a, b) => a.task.localeCompare(b.task) || a.seed - b.seed))
  console.log(`| ${name[r.task]} (seed ${r.seed}, n = ${r.n_test}) | ${pct(r.chance)} | ${pct(r.picks_right)} (${ci(r.picks_right_ci95)}) | ${r.posthoc_ci95 ? `${pct(r.posthoc_picks_right_total_prob)} (${ci(r.posthoc_ci95)})` : '—'} | ${pct(r.says_exactly)} | ${pct(r.probe_features)} | ${pct(r.probe_raw_pixels)} |`);
