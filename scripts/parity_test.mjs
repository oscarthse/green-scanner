// Checks that web/model.js reproduces the Python name model.
//   python scripts/export_web.py && node scripts/parity_test.mjs
// Grade: same top grade and probabilities within 0.001 on 2,000 product names.
// Category (pruned model): reports agreement with the full Python model.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const web = join(dirname(fileURLToPath(import.meta.url)), "..", "web");
const tag = process.argv[2] || "";            // node scripts/parity_test.mjs v2
const DATA = tag ? `data_${tag}` : "data", SFX = tag ? `_${tag}` : "";
await import("file://" + join(web, "model.js").replace(/\\/g, "/"));
const GS = globalThis.GS;
const gm = JSON.parse(readFileSync(join(web, DATA, "grade_model.json"), "utf8"));
const cm = JSON.parse(readFileSync(join(web, DATA, "cat_model.json"), "utf8"));
const buf = f => Buffer.from(readFileSync(join(web, DATA, f), "utf8"), "base64");
const ib = buf("cat_idx.txt"), wb = buf("cat_w.txt");
cm.idx = new Uint16Array(ib.buffer, ib.byteOffset, ib.length / 2);
cm.w = new Float32Array(wb.buffer, wb.byteOffset, wb.length / 4);
const sample = JSON.parse(readFileSync(join(web, "..", "data", `parity_sample${SFX}.json`), "utf8"));

let sameTop = 0, maxDiff = 0, sameCat = 0;
const argmax = a => a.indexOf(Math.max(...a));
for (const s of sample) {
  const p = GS.predictGrade(s.text, gm);
  if (argmax(p) === argmax(s.proba)) sameTop++;
  for (let k = 0; k < p.length; k++) maxDiff = Math.max(maxDiff, Math.abs(p[k] - s.proba[k]));
  if (GS.predictCategory(s.text, gm, cm) === s.cat) sameCat++;
}
const n = sample.length;
console.log(`grade: same top grade ${sameTop}/${n}, max probability difference ${maxDiff.toExponential(2)}`);
console.log(`category (pruned): agrees with full model ${(100 * sameCat / n).toFixed(1)}%`);
const voc = JSON.parse(readFileSync(join(web, DATA, "en_es.json"), "utf8"));
const tr = JSON.parse(readFileSync(join(web, "..", "data", "translate_sample.json"), "utf8"));
const trBad = tr.filter(t => GS.toSpanish(t.text, voc) !== t.es);
console.log(`translation: ${tr.length - trBad.length}/${tr.length} identical to Python`);
for (const t of trBad) console.log(`  ${t.text}: JS "${GS.toSpanish(t.text, voc)}" vs Python "${t.es}"`);
if (sameCat / n < 0.85) console.log("category agreement below 85%: the browser category model is wrong (pruning alone stays above 89%)");
if (sameTop !== n || maxDiff > 1e-3 || trBad.length || sameCat / n < 0.85) { console.log("PARITY FAILED"); process.exit(1); }
console.log("parity passed");
