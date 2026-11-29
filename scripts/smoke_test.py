"""Critical-path smoke test: the exact path we show on demo day, with one product.

Run before every merge and on the demo laptop:  python scripts/smoke_test.py
Exits non-zero (and says why) if any step of the demo would break.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def step(msg):
    print(f"  ok  {msg}")


def main() -> None:
    for f in ["data/products.parquet", "models/model.joblib", "reports/metrics.json"]:
        if not (ROOT / f).exists():
            sys.exit(f"FAIL  {f} missing: run python src/ingest.py then python src/train.py")
    step("data, model and metrics files exist")

    products = pd.read_parquet(ROOT / "data" / "products.parquet").set_index("code")
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    step(f"loaded {len(products):,} products and the model bundle")

    no_cat = products[products["grade"].isna() & (products["categories_tags"].map(len) == 0)]
    with_cat = products[products["categories_tags"].map(len) > 0]
    if no_cat.empty or with_cat.empty:
        sys.exit("FAIL  need products with and without a category to test both paths")

    row = no_cat.iloc[[0]]
    proba = bundle["name_to_grade"].predict_proba(row)[0]
    bundle["name_to_category"].predict_category(row)
    assert abs(proba.sum() - 1) < 1e-6 and set(bundle["name_to_grade"].classes_) <= set("ABCDE")
    step(f"barcode {row.index[0]} with no category → name model")

    row = with_cat.iloc[[0]]
    bundle["model"].predict_proba(bundle["featurizer"].transform(row))
    step(f"barcode {row.index[0]} with a category → full model")

    typed = pd.DataFrame({"product_name": ["Bebida de avena"], "brands": [""]})
    bundle["name_to_grade"].predict_proba(typed)
    step("typed product name → name model")

    if "threshold" not in bundle:
        sys.exit("FAIL  model has no confidence threshold: retrain with the current train.py")
    step(f"'not sure' threshold = {bundle['threshold']:.0%}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
