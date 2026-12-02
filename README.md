# Green Scanner

Predicts an environmental grade (A–E) for food products sold in Spain that have no
Green-Score. The model is trained on Open Food Facts products that already have one.

## Run it end to end

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/ingest.py      # pulls the Spain subset of OFF from Hugging Face → data/off_es.parquet
python src/train.py       # cleans, trains rule baseline + model, writes reports/metrics.json
python scripts/smoke_test.py   # the exact demo path with one product; run before every merge
streamlit run app.py      # barcode or product name → predicted grade
```

## Web app (camera scanning, runs in the browser)

```bash
python scripts/export_web.py        # model + products → web/data/ (rerun after every retrain)
node scripts/parity_test.mjs        # browser model must match Python exactly
python -m http.server -d web 8000   # open http://localhost:8000 (camera works on localhost)
```

`web/` is a static site: deploy the folder to any HTTPS host (e.g. Netlify Drop) to scan with a phone.
Phones only allow the camera on https:// pages.

Hand-checked set (Benchmark, set b): `python scripts/handcheck.py pick` writes 30 candidates to
`eval/handcheck_candidates.csv`; check them by hand, save as `eval/handcheck.csv`, freeze it, then
`python scripts/handcheck.py score`.

`data/` and `models/` are rebuilt by the scripts and not committed.

## Pipeline

| Step | File |
|---|---|
| Ingest OFF (Spain) | `src/ingest.py` |
| Features (category, packaging, origin, diet/palm, organic) | `src/features.py` |
| Rule baselines (most common grade per category; keyword rule on the name) | `src/baseline.py` |
| Food groups for error analysis | `src/groups.py` |
| Name models for products without a category | `src/name_model.py` |
| Training and evaluation (with and without category) | `src/train.py` |
| Demo | `app.py` |
| Smoke test, hand-checked set | `scripts/` |

Decisions and the real/faked table live in [LOG.md](LOG.md).
