/* Green Scanner name model in the browser: an exact port of the scikit-learn pipeline
   TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), sublinear_tf=True, norm="l2")
   + SGDClassifier(loss="log_loss"), one-vs-rest probabilities normalised to sum to 1.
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

  function predictGrade(text, gm) {
    const x = tfidf(text, gm);
    const p = gm.coef.map((row, k) => {
      let s = gm.intercept[k];
      for (const [j, v] of x) s += row[j] * v;
      return 1 / (1 + Math.exp(-s));
    });
    const sum = p.reduce((a, b) => a + b, 0);
    return sum > 0 ? p.map(v => v / sum) : p.map(() => 1 / p.length);
  }

  // Pruned name -> category model (top weights per category; ~95% agreement)
  function predictCategory(text, gm, cm) {
    const x = tfidf(text, gm);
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

  root.GS = { charWbNgrams, nameText, tfidf, predictGrade, predictCategory };
})(typeof globalThis !== "undefined" ? globalThis : this);
