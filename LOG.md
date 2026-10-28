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
