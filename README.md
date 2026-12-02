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

Offline and installable: open the app once (on Wi-Fi), wait for "Offline: model and data saved on this
device" in How good? › Stand settings, then it works with no signal. Install it from Chrome's address
bar (install icon) on the laptop; on a phone this needs the site on HTTPS. After a re-export, bump
`CACHE` in `web/sw.js` and in `saveDataOffline()` in `web/index.html` so devices fetch the new data.

## Model v2 (full Open Food Facts export)

```bash
HF_TOKEN=hf_... python src/ingest.py hf      # full Spain export → data/off_es_full.parquet (10–30 min)
cd src && python train.py --raw data/off_es_full.parquet --tag v2     --max-features 60000 --min-n 20 --multilingual --require-name --words --alpha 3e-6 && cd ..
python scripts/export_web.py --tag v2        # → web/data_v2/
node scripts/parity_test.mjs v2              # browser must match Python
python -m http.server -d web 8000            # compare http://localhost:8000 (v1) with /?data=v2
```

v2 writes `models/model_v2.joblib`, `data/products_v2.parquet`, `reports/v2/`, so v1 and the app keep
working until you switch.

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
