# LOG

One dated entry per decision: what we believed, what we chose, the alternatives, and why.

---

## 2026-10-28 · Work 1: Riskiest question

**Can a model predict the environmental grade (A–E) of Spanish food products from label data
alone (category, ingredients, packaging, origins), and clearly beat a "most common grade per
category" rule?**

If not, either the label doesn't carry enough signal or a simple rule does the job, and the
AI isn't justified.

---

## 2026-10-28 · Work 2: Walking skeleton runs end to end

**What runs:** `src/ingest.py` → `src/train.py` → `streamlit run app.py`. A barcode typed into the
page is looked up in our cleaned table and gets a predicted grade with a confidence.

**First result (held-out 20%, 2,000 Spanish products with a known grade):**

| Predictor | Accuracy | Within one grade |
|---|---|---|
| Majority class (always "E") | 31.5% | 51.6% |
| Category rule (most common grade of most specific category) | 83.5% | 94.1% |
| Gradient boosting (categories + packaging + origin + labels) | **87.9%** | **95.7%** |

**What we learned, and why it matters more than the accuracy:**
- The category rule is already strong (83.5%). That fits how the Green-Score is built: it starts
  from a per-category life-cycle value (Agribalyse). The model only beats it by 4.4 points.
- **100% of labelled products have a category; only 13% of unlabelled ones do.** Products
  without a score are mostly products *without a category*. So the 87.9% is measured on
  products that look nothing like the ones we want to score. Our test set doesn't yet answer
  the riskiest question.
- Origins and packaging are nearly empty in this sample (origin known for 4%, packaging
  material for 10%), so today they contribute little.

**Decision:** next stub to replace is **category inference from product name / ingredients
text** (where AI is really needed), and the evaluation must simulate the real gap: hide the
category of test products and measure again.

**What blocked us:**
- Hugging Face rate-limited the shared ESADE IP (HTTP 429) when we read the 8 GB parquet
  anonymously. Workaround: pull a 13,000-product sample from `search.openfoodfacts.org`
  (10,000 with a grade + 3,000 without). The HF path is kept in `ingest.py` and runs when
  `HF_TOKEN` is set.
- The classic OFF search API (`/api/v2/search`) returned "temporarily unavailable".

**Other decisions:**
- Green-Score's A+ is mapped to A and F to E, to keep the A–E scale of our plan.
- Only the *inputs* of the Green-Score (declared origins, packaging materials, labels) are taken
  from `ecoscore_data`, never its sub-scores, to avoid leaking the answer into the features.

### Real / Stub / Faked (as of end of Work 2)

| Component | Today | Why |
|---|---|---|
| Ingestion of the OFF subset (Spain) | Stub | Real data, but a 13k sample from the search API; the full HF export needs `HF_TOKEN` |
| Cleaning (dedupe by barcode) | Real | Deduplicated on barcode; no range checks yet |
| Category features | Real | OFF category tags as model inputs |
| Category inference for products without one | Faked | Not built; 87% of unscored products have no category → **next** |
| Ingredients parser (animal share, palm oil) | Faked | Fields not in the API sample; parser code exists for the HF columns |
| Packaging parser (plastic / glass / paper / metal) | Real | Keyword map on packaging materials; only 10% coverage |
| Origins parser (local / EU / non-EU) | Real | Parsed from declared origins; only 4% coverage |
| Nutrition and labels | Stub | Organic label used; nutrition not used |
| Rule baseline (most common grade per category) | Real | 83.5% accuracy on held-out Spanish products |
| Green-Score model (gradient boosting) | Real | 87.9% accuracy, trained on Spain only (not yet "all countries") |
| Confidence score | Real | Max class probability from the model (not calibrated) |
| Evaluation | Stub | Accuracy and within-one-grade only; no breakdown by category or completeness |
| Test set that simulates the real gap (no category) | Faked | Not built; current test set flatters the model |
| Manually checked test set | Faked | Not built |
| Barcode lookup | Real | Cleaned table indexed by barcode |
| Streamlit page (barcode → grade) | Real | Shows predicted grade, confidence, official grade when it exists |

---

## 2026-10-28 · Work 2 (cont.): First stub replaced — prediction from the product name

**What we believed:** the 87.9% from the skeleton was measured on products that have a
category, but 87% of unscored products have none. So we tested the case we actually care
about: **hide the category of every test product** and predict again.

**Split change:** 15% of test products shared name + brand with a training product (same item,
different barcode). We now split by name + brand group so the test set only has unseen
products. All numbers below use this split (7,774 train / 2,226 test), so they differ slightly
from the first entry.

| Setting | Predictor | Accuracy | Within one grade |
|---|---|---|---|
| Category known | Majority class | 35.8% | 54.4% |
| Category known | Category rule | 85.3% | 96.5% |
| Category known | Gradient boosting | **89.6%** | 96.6% |
| **Category hidden** | Majority class | 35.8% | 54.4% |
| **Category hidden** | Gradient boosting (same model) | 36.6% | 56.0% |
| **Category hidden** | Name → grade (TF-IDF char n-grams + logistic) | **73.9%** | 89.2% |
| **Category hidden** | Name → category → category rule | **73.9%** | 90.1% |

Name → category hits the rule's exact category 61% of the time.

**What we learned:**
- Without a category, our first model is no better than guessing "E". All its signal came
  from the category.
- The product name recovers most of it: 74% exact, 89–90% within one grade. That doubles the
  majority baseline, and here a three-condition rule can't do the job. **This is the part
  that justifies the AI.**
- Answer to our riskiest question so far: **yes, with a caveat.** We still test on labelled
  products with their category hidden. Real unscored products may differ in other ways
  (shorter names, fewer brands: 47% have a brand vs 80% of labelled ones).

**Decision:** the app uses the full model when OFF has a category, and the name model when it
does not. It shows the inferred "closest category" so the user can see why.

**Technical note:** `CategoryRule` moved to `src/baseline.py`. Defined inside `train.py` it was
pickled as `__main__.CategoryRule`, and the app could not load it.

### Real / Stub / Faked (updated)

| Component | Today | Why |
|---|---|---|
| Ingestion of the OFF subset (Spain) | Stub | Real data, but a 13k sample from the search API; the full HF export needs `HF_TOKEN` |
| Cleaning (dedupe by barcode, group split by name) | Real | No range checks yet |
| Category features | Real | OFF category tags |
| **Category / grade inference from the name** | **Real** | 73.9% with categories hidden |
| Ingredients parser (animal share, palm oil) | Faked | Fields not in the API sample; parser exists for the HF columns |
| Packaging parser | Real | Only 10% coverage |
| Origins parser | Real | Only 4% coverage |
| Nutrition and labels | Stub | Organic label only |
| Rule baseline | Real | 85.3% with category |
| Green-Score model (gradient boosting) | Real | 89.6% with category; trained on Spain only |
| Confidence score | Stub | Class probability, not calibrated (the name model is often 30–50% confident) |
| Evaluation | Real | With category and with category hidden; leak-free group split |
| Error analysis by category / completeness | Faked | Not built → **next** |
| Test on real unscored products | Faked | No ground truth; needs a small manually checked set |
| Barcode lookup | Real | |
| Streamlit page | Real | Picks the model by data available; shows the inferred category |

---

## 2026-11-29 · Demo-day preparation (2 Dec Tool Expo)

**What we believed:** at the expo other teams will scan or name products we have never seen,
and the name model is often only 30–50% confident. Showing a confident-looking wrong grade
would mislead a visitor more than saying "not sure".

**What we changed:**
- **Keyword-rule baseline** (`NameKeywordRule`): the honest "three-condition rule" for products
  with no category (meat/dairy/coffee words → E, fruit/veg/staples words → A or B, else the
  majority grade). Reported in `metrics.json` under `category_hidden.name_keyword_rule`.
- **"Not sure" threshold:** the lowest confidence at which the name model is right at least 80%
  of the time, chosen on out-of-fold predictions on the *training* set so the test set is not
  used to tune it. Below it the app shows "not sure · probably X or Y".
- **Error analysis by food group** → `reports/error_by_group.csv`, and accuracy by confidence
  band → `reports/confidence.csv`.
- **App:** a "Type a product name" tab for products that are not in our 13k sample; a list of
  unscored demo barcodes (`reports/demo_barcodes.csv`); a plain results table instead of raw JSON.
- **Smoke test** (`scripts/smoke_test.py`) for the exact demo path, as asked in Session 3.
- **Hand-checked set tooling** (`scripts/handcheck.py`): picks 30 scored products that look
  unscored (short name, no brand or a store brand), 5 per food group. Still has to be checked
  by hand, one batch of 6 per member.

**Blocker fixed:** on 29 Nov `ingest.py` failed with HTTP 400. The OFF search index renamed
its fields (`countries_tags` → `countries`, `categories_tags` → `categories`,
`ecoscore_*` → `environmental_score_*`) and no longer returns `ecoscore_data`. Origins,
packaging and labels now come from the product's own declared fields. Ingredients analysis
(vegan, palm oil) and the ingredient count are now returned too, so those features are no longer
empty. Labels that are themselves a score (Nutri-Score, Green-Score) are dropped to avoid leaking
the answer. Because the data changed, the numbers below replace the 10 Nov ones.

**Second blocker, caught in the results:** the first run gave grades A and E only (no B, C, D)
and a meaningless 95.5%. The search ranks hits by relevance and stops at 10,000, so one "any
grade" query was filled entirely by the rarest grades (A+ and F). We now query each grade
separately: 2,000 products per grade A–E. Classes are balanced on purpose, so the majority
baseline is about 20% by construction and the accuracy is not a natural-distribution figure.

**Results (29 Nov, balanced sample: 7,672 train / 1,979 test, leak-free group split):**

| Setting | Predictor | Exact | Within one grade |
|---|---|---|---|
| Category known | Majority class | 19.4% | 57.8% |
| Category known | Category rule | 74.7% | 93.8% |
| Category known | Gradient boosting | **85.7%** | 95.6% |
| Category hidden | Majority class | 19.4% | 57.8% |
| Category hidden | Keyword rule on the name (no AI) | 22.4% | 61.4% |
| Category hidden | Gradient boosting (same model) | 27.8% | 63.0% |
| Category hidden | Name → grade (TF-IDF + logistic) | **66.2%** | 86.4% |
| Category hidden | Name → category → rule | 64.4% | 85.4% |

**Confidence:** threshold 65% (chosen on training folds). 54% of products are shown with a
grade, and those are right 83.7% of the time; the other 46% show "not sure" (they would have been
right only 46% of the time).

**Error analysis (name model, category hidden):** weakest on ready meals (53%) and drinks (57%),
strongest on meat & fish (71%) and dairy (69%). At the expo we demo strong groups first and say
openly that drinks and ready meals are where it should not be trusted.

**What we learned:**
- The honest no-AI rule (keywords) barely beats guessing (22.4% vs 19.4%). The name model triples
  it. This answers the PAIBS test: a three-condition rule does not do the job.
- With a category, the model now beats the category rule by 11 points (vs 4 on 10 Nov), because
  ingredients analysis (vegan, palm oil) and ingredient counts are finally in the data.
- These are balanced-class figures; on the natural distribution the numbers would differ.

**Known limitation found while testing:** fresh, loose produce is under-represented, because
loose items usually have no barcode and so are rarely in Open Food Facts. Typing "naranja"
returns "not sure · probably C or D" with orange juice as the closest category: the model leans
toward packaged products. One-word names are ambiguous; full names as printed on the pack work
better.

**Real / Stub / Faked changes:** ingredients analysis (vegan, palm oil, ingredient count) Faked →
Real, now in the data; confidence score Stub → Real (thresholded, still not calibrated); error
analysis Faked → Real; test on real unscored products stays Faked until `eval/handcheck.csv`
exists.

**Process:** PR #1 was merged by Nadim on 29 Nov without a review, because of the 2 Dec deadline.
The team was asked to review it after the merge.

---

## 2026-12-02 · Session 3 work, written before the expo

Session 3 (11 Nov) was cancelled because of the strike; its slides ask for these outputs.
We wrote them on the day of the expo, so they record where we actually are, not a plan we
followed from 11 Nov.

### Press release (also our demo and video script)

**Shoppers in Spain can now see an environmental grade for food that never had one.**
Most Spanish products in Open Food Facts have no Green-Score, and 87% of those have no category
either, so shoppers have nothing to compare. Green Scanner takes a barcode or a product name as
it reads on the pack and predicts an A–E grade. When it is not confident enough, it says
"not sure" and names the two most likely grades instead of guessing.

- **Data:** 12.6k Spanish products from the Open Food Facts search API, about 2,000 per grade.
- **Model:** right grade for 2 in 3 products without a category, within one grade for
  nearly 9 in 10. Guessing gets 19%, a keyword rule 22%.
- **Not real yet:** a test on truly unscored products (hand-checked set) and calibrated
  confidence.
- **Quote:** to be replaced by a real line from a visitor at the expo.

### Pre-mortem: top 3 risks for the expo

| Risk | Likelihood | Impact | Fallback | Decision rule |
|---|---|---|---|---|
| App will not start on the demo laptop | Medium | High | Second laptop; screenshots | Smoke test must pass on the presenting laptop the morning of the expo |
| A visitor's barcode is not in our 13k sample | High | Medium | "Type a product name" tab | Always offer the name tab when a barcode is missing |
| A live prediction is wrong or "not sure" | High | Medium | Say up front that drinks and ready meals are weakest | Present "not sure" as a feature; never hide a wrong grade |

### Milestones: plan vs what happened

| Milestone | Planned | Status on 2 Dec |
|---|---|---|
| Keyword-rule baseline | 29 Nov | Done (22.4%) |
| "Not sure" threshold, error analysis, demo list | 30 Nov | Done |
| Hand-checked set (30 products) | 30 Nov | **Not done**: tooling ready, no rows checked. Stays Faked |
| Code freeze | 30 Nov | Held: no feature changes since 29 Nov |
| Smoke test swap with someone outside the team | 1 Dec | Not done |
| Rehearsal | 1 Dec | To do before the session |

### Team rules

| Topic | Our rule |
|---|---|
| Branches | Work on a branch, merge to `main` through a pull request |
| Review | Another member reviews before merging. Broken once (PR #1), logged above |
| Integration | `main` must always run end to end |
| Testing | `python scripts/smoke_test.py` passes before any merge and before every demo |

### Expo feedback log (filled in during Session 4)

| Team | Product tried | Grade shown, looked right? | Where they got stuck | Would you use it at the shelf? | What would you change first? | Our action |
|---|---|---|---|---|---|---|
| | | | | | | |
| | | | | | | |
| | | | | | | |
| | | | | | | |

---

## 2026-12-02 · App redesign for the expo (branch `ui-polish`)
**Why:** the demo page looked like a raw prototype: barcodes had to be copied from a table, the
grade was a plain coloured box, and the results panel was text only. Visitors get the keyboard by
minute 2, so the page has to explain itself without us.
**What we did:** visual changes only, model, threshold and metrics untouched. Green theme
(`.streamlit/config.toml`); an A–E strip like the one on packs that highlights the predicted grade
(or the two candidates, with a dashed outline, when "not sure"); clickable demo products and
example names instead of copying barcodes; confidence and official grade as cards; probability
chart in grade colours with the 65% threshold drawn as a dashed line; results panel as metric
cards and a progress-bar table by food group. Replaced the deprecated `use_container_width`.
This breaks our 30 Nov code freeze; `main` (commit d54a2e6) stays the fallback until a teammate
reviews and merges the PR.
**Result:** smoke test passes; headless run of every path (demo product → A 97%, unknown barcode
→ error message, "Café molido" → E 98%, "Bebida de avena" → not sure, C or B, 51%) with no
exceptions or warnings. Look not yet checked on the demo laptop's screen.

---

## 2026-12-02 · Four demo features: greener swap, compare, feedback form, session history
**Why:** the expo asks for visitor feedback in a table (Level 4, "Shown"), and a grade on its own
does not tell a shopper what to buy instead. We wanted the demo to answer "so what do I pick?"
and to collect feedback without someone typing notes on the side.
**What we did:** (1) **Greener swap**: under each result, up to 3 real scored products in the same
category with a better *official* Green-Score. OFF category tags are crowdsourced (a tomato sauce
and a skyr were tagged "cheeses"), so a candidate is kept only if the name model also places its
own name in that category. (2) **Compare two**: a third tab grades two typed names side by side
and names the lower-impact one only when both are above the 65% threshold. (3) **Visitor feedback
form** with the same columns as our expo feedback table; rows are saved to
`feedback/expo_feedback.csv` (not committed: visitor comments) to copy into this log.
(4) **Tried at the stand**: per-session history of every product and grade shown, downloadable as
CSV. Model, threshold and metrics unchanged.
**Result:** smoke test passes; headless test with no exceptions. Swaps: Queso Burgos → three
C-grade "queso tierno" products; Leche entera → C-grade whole milks; Galletas maría → B-grade
spelt María biscuits; Café molido → none (no better-graded ground coffee in our sample). Compare
Leche entera vs Gazpacho → "Gazpacho is likely the lower-impact choice (A vs D)". A test feedback
row saved correctly and was deleted. Before the filter, 1 of 3 cheese swaps was a tomato sauce.

---

## 2026-12-02 · Moved the demo from Streamlit to a browser app with camera scanning
**Why:** our idea is a scanner a shopper uses at the shelf, but the Streamlit app needs our laptop
running Python, cannot scan live (only `st.camera_input` photos plus an extra decoder), and phones
refuse the camera on a plain `http://laptop-ip:8501` page. Deploying Streamlit over HTTPS would
need the 157 MB model, above GitHub's 100 MB file limit.
**What we did:** `web/` is a static site that runs our model in the browser.
`scripts/export_web.py` exports the name → grade model (TF-IDF char n-grams + SGD) in full and
pre-computes every barcode product with the app's own logic (full model when OFF has a category).
`web/model.js` re-implements the scikit-learn pipeline in JavaScript. New: live camera scanning
(ZXing, EAN/UPC), and barcodes outside our 12.6k sample are looked up live on Open Food Facts and
graded from their name. Kept from the Streamlit version: "not sure" below 65%, A–E label,
probability bars, greener swaps, compare, feedback form (now exports LOG.md rows), history,
"How good is it?". The 718-class name → category model is too big for a phone, so only its 800
largest weights per category are kept; it is used only for "closest category" and swaps on typed
or live-looked-up names, never for the grade. The Streamlit app stays on `main` as the fallback.
**Result:** `scripts/parity_test.mjs` on 2,000 product names: same top grade 2,000/2,000, largest
probability difference 0.0000018, so the browser grades exactly like Python. Pruned category model
agrees with the full one on 95.2% of names. Headless Chrome run of every path, no script errors:
Queso Burgos → D 82%, Bebida de avena → not sure C/B 51%, Gazpacho barcode → A 97%, Nutella
barcode (not in our sample, looked up live) → E 72%, official Green-Score E. Camera scanning not
yet tested on a real device; phones need the site on HTTPS (Netlify), the laptop works on
localhost.

---

## 2026-12-02 · Web app redesigned to match our phone mockup
**Why:** the first browser version was a desktop page with tabs; our mockup (three phone screens:
Scan, Confident result, Not sure) is how a shopper would actually use it at the shelf.
**What we did:** rebuilt `web/index.html` as a phone-width app: Scan screen (camera viewfinder you
tap to start, "Scan barcode | Type a name" switch, demo products, Recent list), Result screen
(big grade tile with "Low impact"…"Very high impact", confidence pill, A–E strip, "How sure is the
model?" bars with the 65% line, greener swap, "Scan another product"), Not-sure screen (dashed "?",
"Probably C or B", the two candidates outlined, "Add full name" / "Scan instead"). History (with
Compare) and "How good is it?" (with the feedback form) are tabs in the bottom menu. Logic, model
files, camera scanning and live Open Food Facts lookup unchanged.
**Result:** headless Chrome run of every path, no script errors: demo barcode Gazpacho → A 97%
"Low impact"; typed "Bebida de avena" → not sure, C or B, 51%, swaps to three A-graded oat drinks;
"Add full name" returns to the name field; Nutella (not in sample) → E 72%, official E; compare
Leche entera vs Gazpacho → Gazpacho (A vs D); feedback saves. Camera still to be tested on a real
phone over HTTPS.

---

## 2026-12-02 · English product names: translation dictionary before the model
**Why:** the name model learned its vocabulary from mostly Spanish product names, so English names
were graded worse. On 20 matched product pairs, the English name got the same grade as the Spanish
one only 13/20 times, with clear errors ("Chicken breast" → B vs "Pechuga de pollo" → E, "Tuna in
oil" → A vs "Atún en aceite" → E) and fewer confident answers (9 vs 13).
**What we did:** an English → Spanish food vocabulary (`src/en_es.json`, about 330 words and 90
phrases) applied to typed and live-looked-up names before the model: longest phrase first, then
single words with a plural fallback; unknown words (brands, Spanish words) are kept, so Spanish
names pass through unchanged. Same rules in `src/translate.py` (Streamlit) and `web/model.js`
(browser); the parity test now also checks both give identical translations. The app shows
"Read as: …" when it translated. The model, threshold and metrics are unchanged. We chose this over
retraining on English OFF names because retraining would change every reported number on the day
of the expo; retraining with English names is the better long-term fix.
**Result:** set 1 (the 20 pairs above, used while writing the dictionary): same grade as Spanish
13/20 → 20/20, confident answers 9 → 13 (Spanish: 13). Set 2 (20 pairs written before the
dictionary, held out): 13/20 → 18/20, confident 11 → 17 (Spanish: 15). The two held-out misses:
"Oat flakes" ("flakes" was missing; added afterwards, so set 2 is no longer clean) and "Fresh eggs"
(word-by-word translation gives "fresco huevos", not the plural "frescos"). Translation parity
JS vs Python: 20/20 identical. Spanish names: unchanged.

---

## 2026-12-02 · Web app: "Why this grade?" and "In this category"
**Why:** a grade alone asks visitors to trust a black box. They should see what drove it and how
it compares with real official grades.
**What we did:** (1) **Why this grade?** The name model is linear, so each grade's score is a sum
over the name's character n-grams; each word gets the share of its own n-grams, and we show the
grade it pushes toward most and how strongly (`explain()` in `web/model.js`). Shown for name-based
predictions; products graded by the full model say so instead. (2) **In this category:** the
official Green-Scores of all scored products in the predicted category, from our data
(`web/data/cat_grades.json`, exported by `scripts/export_web.py`).
**Result:** "Queso Burgos" → queso → D, burgos → D; category cheeses: 871 products, C 24%, D 61%,
E 14%. "Chicken breast" (read as "pechuga de pollo") → pollo → E, pechuga → E; chickens: 67
products, 94% E. "Bebida de avena sin azúcar" → bebida → B, azúcar → A, avena → C: the words
disagree, matching the model's "not sure". Headless Chrome: no script errors.

---

## 2026-12-02 · Web app: basket and compare-by-scanning
**Why:** shoppers choose between products and buy several at once; one grade at a time does not
answer "which should I take?" or "how green is my trip?".
**What we did:** every result has "Add to basket" and "Compare with…". The new Basket tab shows a
basket grade (average of the items, official grade when known, else predicted; A = 0 … E = 4,
rounded), the A–E breakdown, the best greener swap per item, and the score if all swaps were
taken. "Compare with…" keeps the current product, you scan, tap or type a second one (barcodes
included), and both are shown side by side; a winner is named only when neither is "not sure".
The name-only compare in History uses the same rule.
**Result:** headless Chrome, no script errors: Queso Burgos (D) + Chicken breast (E) + Gazpacho
barcode (A) → basket C, score 2.3; with 2 swaps (queso tierno C, contramuslos D) → 1.7, still C.
Compare-by-scanning Leche entera vs the Gazpacho barcode → "Gazpacho is likely the lower-impact
choice (A vs D)". Removing an item updates the count. First version said "no swap would lower the
grade" when swaps lowered the score but not the rounded letter; fixed to show the score.

---

## 2026-12-02 · Web app: offline fonts, idle demo tour, camera choice, torch, USB scanner
**Why:** the demo runs on our laptop at a stand: the Wi-Fi may drop, the stand is sometimes
empty, the laptop webcam is not always the best camera, and a handheld barcode scanner is faster
than a webcam.
**What we did:** fonts (Inter, Space Grotesk, both SIL Open Font License) stored in
`web/vendor/fonts/`, so everything except the live Open Food Facts lookup works offline. "Stand
settings" in "How good?" turns on an idle demo tour: after 45 s without a touch the app cycles
through five example products every 7 s with a "tap anywhere" banner; any touch stops it, and
tour views are not saved to history. Once the camera starts, a picker lists every camera (laptop,
USB, phone front/back) and a Torch button appears when the camera supports it. A handheld USB
scanner (types digits quickly, then Enter) works anywhere outside a text field.
**Result:** headless Chrome, no script errors: fonts load from local files (no Google request);
simulated scanner keystrokes for 8436556380419 open Gazpacho A 97%; the tour shows Gazpacho, then
Chicken breast after 7 s, stops on a tap, and history stays at 1 entry. Camera picker and torch
need a real camera: still to test on the demo laptop.

---

## 2026-12-02 · Model v2 pipeline prepared (full export, multilingual names, calibration)
**Why:** v1 learns from a 12.6k sample balanced by hand (2,000 per grade), mostly Spanish names,
with uncalibrated confidence; products looked up live were graded from their name even when Open
Food Facts gives their category.
**What we did:** `src/ingest.py hf` now writes the full Spain export to its own file
(`data/off_es_full.parquet`) with every language's name and the ingredients text (query
dry-run on a local file with the same schema; all 20 columns checked against the published
schema). `src/train.py` gained options for v2: `--multilingual` (each training product's names in
every language become training rows; the split is made on products first, and an English-names
test is reported), `--calibrate` (softmax at a temperature fitted on out-of-fold training scores;
calibration error reported before/after), `--max-features`, `--min-n`, `--require-name`, `--tag`
(v2 writes `model_v2.joblib`, `products_v2.parquet`, `reports/v2/`, `web/data_v2/`). The web app
loads v2 with `?data=v2`, and a barcode looked up live whose Open Food Facts category we know is now
graded from that category's real grades (category rule) instead of its name.
**Result:** retraining v1 with the new code reproduces every v1 number exactly. The v2 path runs end
to end on test data; real v2 numbers come after the full download. Found and fixed on the way:
(1) the browser category model reused the grade model's vocabulary; on v1 the two vocabularies
are identical, so it agreed 95.2% and the bug was hidden, but on v2-shaped data it agreed 1.3%;
it now has its own vocabulary (v1 still 95.2%, v2 test path 93.9%) and the parity test fails
below 90%. (2) `CategoryRule.predict` and `food_group` crashed on products with no known category
(pandas NaN is truthy); never triggered with v1 settings. Live Nutella now: category
chocolate-spreads (29 products) → not sure, E or D, 59%.

---

## 2026-12-02 · Model v2 trained on the full Open Food Facts export
**Why:** v1 learned from a 12.6k sample balanced by hand, its accuracy was not a real-world figure,
English names were only translated, and its confidence was not calibrated.
**What we did:** downloaded the full Spain subset of the Hugging Face export (355,008 products,
84,581 with a Green-Score, 14 min) and trained v2 with `--multilingual --calibrate
--max-features 60000 --min-n 20 --require-name` (65,693 training products, 75,975 training names
incl. 2,146 English and 1,585 French; 17,911 test products; 7 min). Grades now in their natural
proportions (E 27%, B 25%, D 18%, A 16%, C 13%). Exported to `web/data_v2/` (open the app with
`?data=v2`); v1 is untouched.
**Result (v2's own test set, natural distribution, unseen products):** name only 75.1% exact /
90.6% within one grade (majority 30.3%, keyword rule 34.3%); with category: rule 81.0%, model
91.3%. "Not sure" threshold re-picked on training folds: 45% (calibrated probabilities are lower);
86% of products get a grade, right 80.8% of the time. Calibration error 0.072 → 0.031
(temperature 1.27). Weakest: snacks & sweets 61%, drinks 68%; strongest: meat & fish 86%.
**Fair comparison** (same 16,133 test products, none in v1's data): v1 68.0% → v2 75.3% exact;
shown as sure 58% → 86%; English names of those products (449): v1 48.1% (50.8% with the
dictionary) → v2 56.6% raw, 55.2% with the dictionary, so v2 reads English without translating.
Browser parity: same grade on 2,000/2,000 names; trimmed category model 93.7% (2,000 weights per
category; 800 gave 89.8%). Bugs found: missing tag lists and missing brands in the full export
crashed training (demo barcodes) and made the browser data invalid JSON (`NaN`); both fixed, the
export now refuses NaN. Still faked: a test on truly unscored products (hand-checked set).

---

## 2026-12-02 · Better name model for v2: words + letter fragments, no extra calibration
**Why:** the v2 name model read only letter fragments; we wanted a more accurate one. We also
checked a worry that "milk can't be D": in our data 71% of cow's milk (1,404 products) has an
official Green-Score of D (whole milk 72%), plant-based drinks are mostly A–B, so D is right.
**What we did:** `scripts/benchmark_models.py` compared six name models on the exact v2 split
(17,911 unseen products, name only): letter fragments capped at 60k (75.1%), full vocabulary
(75.2%), less regularisation (75.6%), fragments + whole words and word pairs with SGD (76.7%),
same with a linear SVM (76.9%), with full logistic regression (74.4%). We chose fragments + words
with SGD (`--words --alpha 3e-6`): as accurate as the SVM and it keeps probabilities for "not
sure" and "Why this grade?". Ported the word features to `web/model.js` ("Why this grade?": a word
counts fully, each word pair it is in counts half). Ceiling check: products with exactly the same
name often have different official grades (e.g. "aceite de oliva virgen extra": 1,705 products,
C 99 / D 80 / E 1,524), so even a perfect memory of names is right only 86.5% of the time on
shared names; packaging, origin and labels matter and are not in the name.
**Result:** name only 75.1% → 76.7% exact, 90.6% → 92.0% within one grade; English names 56.9% →
57.7%; every food group up (snacks & sweets 61 → 63%, drinks 68 → 72%). Calibration: with words the
raw probabilities are already honest (error 0.011) and our temperature made them worse (0.023), so
the final v2 has none; the "not sure" cut-off re-picked on training folds is 55%: 84% of products
get a grade, right 83.0% of the time (bands: 80–90% confident → 87.7% right, 90–100% → 95.4%).
Browser parity: same grade on 2,000/2,000 names. Training takes ~20 min. Live checks: orange juice
went from "not sure" to D 74% (61 of 78 real "zumo de naranja" products are D).

---

## 2026-12-02 · Swaps you can buy, your footprint over time, offline and installable
**Why:** to be worth using instead of asking a chatbot, the app must do what a chatbot cannot at
the shelf: suggest a swap that is actually in this shop, remember what you buy, and work where
supermarkets have no signal.
**What we did:** (1) **Better swaps:** products with Open Food Facts categories now use their real
most specific category (the name model's guess only when there is none); swap candidates are kept
per grade (10 per grade A–D per category) and ranked by name similarity (cosine of the model's
TF-IDF vectors), then grade. (2) **"Shopping at":** a supermarket choice (Mercadona, Carrefour, Dia,
Lidl, Eroski, Alcampo, Consum, Aldi, bonÀrea, El Corte Inglés, Bonpreu); swaps of that shop's own
brands (Hacendado, Milbona, Dia…, matched as whole words on the first brand) come first, marked
"Sold at …"; other brands say "may not be stocked here". (3) **Your footprint:** "Save this trip" in
the basket stores dated trips on the device; the You tab shows the basket score by month, the
trend, and the 5 highest-impact regular buys with a swap each. A labelled "sample trips" button
fills it for demos; "Delete my saved trips" clears it. (4) **Offline and installable:** web-app
manifest, generated icons, and a service worker (app files cached on install; the page saves its
model data into the same cache once the worker is ready). An offline banner appears without
signal; Stand settings shows when the device is ready.
**Result:** swaps before → after similarity ranking: Pechuga de pollo "arroz con pollo al curry" →
"Pechuga de pollo fileteada (D)"; Queso Burgos "Skyr con ruibarbo" → "Queso de Burgos 0% grasa (C)";
Chorizo picante "Sobrasada" → "Chorizo Picante Extra (D)". Own-brand candidates in v2: Carrefour
1,081, Mercadona 843, Lidl 496, Eroski 454, Dia 390, Alcampo 380. With Mercadona chosen, Queso Burgos
→ three Hacendado/Mercadona fresh cheeses (C), "Sold at Mercadona"; with Lidl, Leche entera →
"Leche entera BIO ORGANIC, Milbona (B), Sold at Lidl". Sample trips: Aug D 2.5 → Dec C 2.0
("greener"). Offline, strict test: after one visit, server stopped and Chrome's normal cache deleted,
the v2 app loaded entirely from the service-worker store (66 MB incl. all model data). First
attempt failed: data loaded before the worker took control was not saved, so the page now saves it
itself. Phones need HTTPS to install and to use the camera.
