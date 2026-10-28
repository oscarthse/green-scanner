# Green Scanner

Predicts an environmental grade (A–E) for food products sold in Spain that have no
Green-Score. The model is trained on Open Food Facts products that already have one.

## Run it end to end

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/ingest.py      # pulls the Spain subset of OFF from Hugging Face → data/off_es.parquet
python src/train.py       # cleans, trains rule baseline + model, writes reports/metrics.json
streamlit run app.py      # barcode → predicted grade
```

`data/` and `models/` are rebuilt by the scripts and not committed.

## Pipeline

| Step | File |
|---|---|
| Ingest OFF (Spain) | `src/ingest.py` |
| Features (category, packaging, origin, diet/palm, organic) | `src/features.py` |
| Rule baseline (most common grade per category) | `src/baseline.py` |
| Name models for products without a category | `src/name_model.py` |
| Training and evaluation (with and without category) | `src/train.py` |
| Demo | `app.py` |

Decisions and the real/faked table live in [LOG.md](LOG.md).
