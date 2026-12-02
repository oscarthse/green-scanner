/* Green Scanner name model in the browser: an exact port of the scikit-learn pipeline
   TfidfVectorizer(analyzer="char_wb", sublinear_tf=True, norm="l2")
   [+ v2 "words": TfidfVectorizer(analyzer="word", ngram_range=(1,2), token_pattern=r"(?u)\b\w+\b"),
      each part L2-normalised on its own, word features after the char features]
   + SGDClassifier(loss="log_loss"): v1 one-vs-rest probabilities normalised to sum to 1,
   v2 calibrated softmax(scores / temperature).
   Shared by index.html and scripts/parity_test.mjs. */
(function (root) {
  "use strict";

  // sklearn's _char_wb_ngrams: pad each word with spaces, n-grams inside the word only,
  // a word shorter than n is counted once and larger n are skipped for it
  function charWbNgrams(text, minN, maxN) {
    const grams = [];
    for (const word of text.replace(/\s\s+/g, " ").split(/\s+/)) {
      if (!word) continue;
      const w = " " + word + " ";
      const len = [...w].length, chars = [...w];
      for (let n = minN; n <= maxN; n++) {
        let offset = 0;
        grams.push(chars.slice(offset, offset + n).join(""));
        while (offset + n < len) {
          offset += 1;
          grams.push(chars.slice(offset, offset + n).join(""));
        }
        if (offset === 0) break;
      }
    }
    return grams;
  }

  // name_text() in src/name_model.py: product name + " " + brand, lower-cased
  function nameText(name, brand) {
    return ((name || "") + " " + (brand || "")).toLowerCase();
  }

  // Sparse TF-IDF vector: Map(featureIndex -> weight), L2-normalised
  function tfidf(text, gm) {
    if (!gm.index) gm.index = new Map(gm.vocab.map((g, i) => [g, i]));
    const counts = new Map();
    for (const g of charWbNgrams(text.toLowerCase(), gm.ngram_range[0], gm.ngram_range[1])) {
      const j = gm.index.get(g);
      if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
    }
    let norm = 0;
    for (const [j, c] of counts) {
      const v = (1 + Math.log(c)) * gm.idf[j];
      counts.set(j, v);
      norm += v * v;
    }
    norm = Math.sqrt(norm);
    if (norm > 0) for (const [j, v] of counts) counts.set(j, v / norm);
    return counts;
  }

  // sklearn's word analyzer: tokens = \b\w+\b (Python) on the lower-cased text, then 1..n word n-grams
  function wordNgrams(text, minN, maxN) {
    const toks = text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
    const grams = [];
    for (let n = minN; n <= Math.min(maxN, toks.length); n++)
      for (let i = 0; i + n <= toks.length; i++) grams.push(toks.slice(i, i + n).join(" "));
    return grams;
  }

  // Features of the whole grade model: char part (indices from 0) + word part (after an offset)
  function features(text, gm) {
    const x = tfidf(text, gm);
    const wm = gm.word;
    if (!wm) return x;
    if (!wm.index) wm.index = new Map(wm.vocab.map((g, i) => [g, i]));
    const counts = new Map();
    for (const g of wordNgrams(text, wm.ngram_range[0], wm.ngram_range[1])) {
      const j = wm.index.get(g);
      if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
    }
    let norm = 0;
    for (const [j, c] of counts) { const v = (1 + Math.log(c)) * wm.idf[j]; counts.set(j, v); norm += v * v; }
    norm = Math.sqrt(norm);
    for (const [j, v] of counts) x.set(wm.offset + j, norm > 0 ? v / norm : 0);
    return x;
  }

  function predictGrade(text, gm) {
    const x = features(text, gm);
    const s = gm.coef.map((row, k) => {
      let v = gm.intercept[k];
      for (const [j, w] of x) v += row[j] * w;
      return v;
    });
    if (gm.temperature) {  // model v2: calibrated softmax(scores / T)
      const z = s.map(v => v / gm.temperature), m = Math.max(...z);
      const e = z.map(v => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
      return e.map(v => v / sum);
    }
    const p = s.map(v => 1 / (1 + Math.exp(-v)));  // model v1: one-vs-rest, normalised
    const sum = p.reduce((a, b) => a + b, 0);
    return sum > 0 ? p.map(v => v / sum) : p.map(() => 1 / p.length);
  }

  // Pruned name -> category model (top weights per category), with its own TF-IDF vocabulary
  function predictCategory(text, gm, cm) {
    const x = tfidf(text, cm.vocab ? cm : gm);  // the category model has its own vocabulary
    let best = -1, bestScore = -Infinity;
    for (let c = 0; c < cm.labels.length; c++) {
      let s = cm.intercept[c];
      for (let i = cm.offsets[c]; i < cm.offsets[c + 1]; i++) {
        const v = x.get(cm.idx[i]);
        if (v !== undefined) s += cm.w[i] * v;
      }
      if (s > bestScore) { bestScore = s; best = c; }
    }
    return cm.labels[best];
  }

  // "Why this grade?": the model is linear, so each grade's score is a sum over n-grams.
  // Each word gets the share of its own n-grams; we report the grade each word pushes
  // toward most (its score minus the average over grades) and how strongly.
  function explain(text, gm) {
    const x = features(text, gm);
    const t = text.toLowerCase();
    const full = new Map();
    for (const g of charWbNgrams(t, gm.ngram_range[0], gm.ngram_range[1])) {
      const j = gm.index.get(g);
      if (j !== undefined) full.set(j, (full.get(j) || 0) + 1);
    }
    const words = [...new Set(t.replace(/\s\s+/g, " ").split(/\s+/).filter(w => w.length > 2))];
    const K = gm.classes.length;
    return words.map(w => {
      const own = new Map();
      for (const g of charWbNgrams(w, gm.ngram_range[0], gm.ngram_range[1])) {
        const j = gm.index.get(g);
        if (j !== undefined) own.set(j, (own.get(j) || 0) + 1);
      }
      const s = new Array(K).fill(0);
      for (const [j, c] of own) {
        const v = (x.get(j) || 0) * c / full.get(j);
        for (let k = 0; k < K; k++) s[k] += v * gm.coef[k][j];
      }
      if (gm.word) {  // v2: the word itself counts fully, each word pair it is in counts half
        const wm = gm.word, tok = (w.match(/[\p{L}\p{N}_]+/gu) || [""])[0];
        for (const [g, j] of [[tok, wm.index.get(tok)], ...wordNgrams(t, 2, 2).filter(b => b.split(" ").includes(tok)).map(b => [b, wm.index.get(b)])]) {
          if (j === undefined) continue;
          const share = g.includes(" ") ? 0.5 : 1, v = (x.get(wm.offset + j) || 0) * share;
          for (let k = 0; k < K; k++) s[k] += v * gm.coef[k][wm.offset + j];
        }
      }
      const mean = s.reduce((a, b) => a + b, 0) / K;
      let best = 0;
      for (let k = 1; k < K; k++) if (s[k] > s[best]) best = k;
      return { word: w, grade: gm.classes[best], strength: s[best] - mean };
    }).filter(e => e.strength > 0.05).sort((a, b) => b.strength - a.strength);
  }

  // English -> Spanish food vocabulary (src/translate.py, same rules): longest phrase first,
  // then single words with a plural -> singular fallback; unknown words kept as typed
  function toSpanish(text, voc) {
    if (voc.off) return String(text).toLowerCase().trim();  // model v2: learned English itself
    if (!voc.p) {
      voc.p = new Map(Object.entries(voc.phrases).map(([k, v]) => [k.replace(/-/g, " ").split(/\s+/).join(" "), v]));
      voc.longest = Math.max(...[...voc.p.keys()].map(k => k.split(" ").length));
    }
    const word = w => {
      if (Object.prototype.hasOwnProperty.call(voc.words, w)) return voc.words[w];
      for (const [suf, rep] of [["ies", "y"], ["es", ""], ["s", ""]]) {
        const base = w.slice(0, -suf.length) + rep;
        if (w.endsWith(suf) && w.length > suf.length + 2 && Object.prototype.hasOwnProperty.call(voc.words, base)) return voc.words[base];
      }
      return null;
    };
    const toks = String(text).toLowerCase().replace(/-/g, " ").match(/[\p{L}\p{N}_']+/gu) || [];
    const out = [];
    for (let i = 0; i < toks.length;) {
      let hit = false;
      for (let n = Math.min(voc.longest, toks.length - i); n > 1; n--) {
        const key = toks.slice(i, i + n).join(" ");
        if (voc.p.has(key)) { out.push(voc.p.get(key)); i += n; hit = true; break; }
      }
      if (!hit) { out.push(word(toks[i]) || toks[i]); i++; }
    }
    return out.join(" ");
  }

  root.GS = { charWbNgrams, wordNgrams, nameText, tfidf, features, predictGrade, predictCategory, toSpanish, explain };
})(typeof globalThis !== "undefined" ? globalThis : this);
