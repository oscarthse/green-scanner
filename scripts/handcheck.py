"""The 30-product hand-checked set from our Benchmark (Session 2, Work 3).

  python scripts/handcheck.py pick   → eval/handcheck_candidates.csv
      30 scored products that LOOK unscored (short name, no brand or a store
      brand), 5 per food group, spread over grades. Each member checks 6 on the
      OFF product page (url column), fixes or removes bad rows, and saves the
      result as eval/handcheck.csv. Freeze it before running `score`.

  python scripts/handcheck.py score  → accuracy on eval/handcheck.csv
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from baseline import CategoryRule, NameKeywordRule  # noqa: E402
from groups import food_group  # noqa: E402

STORE_BRANDS = ("hacendado", "dia", "carrefour", "eroski", "alcampo", "auchan", "lidl",
                "aldi", "consum", "bonpreu", "mercadona", "el corte ingles", "condis")


def unscored_like(df: pd.DataFrame) -> pd.Series:
    brand = df["brands"].fillna("").str.lower()
    short = df["product_name"].fillna("").str.split().str.len().between(1, 4)
    return short & (brand.eq("") | brand.apply(lambda b: any(s in b for s in STORE_BRANDS)))


def pick() -> None:
    df = pd.read_parquet(ROOT / "data" / "products.parquet")
    df = df[df["grade"].notna() & unscored_like(df)].copy()
    rule = CategoryRule().fit(df)
    df["group"] = df["categories_tags"].map(rule.category).map(food_group)
    picks = []
    for group, g in df[df["group"] != "other"].groupby("group"):
        # one per grade first, then fill to 5
        first = g.groupby("grade").sample(1, random_state=42)
        rest = g.drop(first.index).sample(max(0, 5 - len(first)), random_state=42)
        picks.append(pd.concat([first, rest]).head(5))
    out = pd.concat(picks)[["code", "product_name", "brands", "group", "grade"]]
    out = out.rename(columns={"grade": "official_grade"})
    out["url"] = "https://world.openfoodfacts.org/product/" + out["code"].astype(str)
    out["checked_by"] = ""
    (ROOT / "eval").mkdir(exist_ok=True)
    out.to_csv(ROOT / "eval" / "handcheck_candidates.csv", index=False)
    print(f"wrote {len(out)} candidates; grades: {out['official_grade'].value_counts().to_dict()}")


def score() -> None:
    path = ROOT / "eval" / "handcheck.csv"
    if not path.exists():
        sys.exit("eval/handcheck.csv missing: check the candidates by hand first")
    ev = pd.read_csv(path, dtype={"code": str})
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    train = pd.read_parquet(ROOT / "data" / "products.parquet")
    keyword = NameKeywordRule().fit(train[train["grade"].notna()])
    truth = ev["official_grade"].to_numpy()
    for label, pred in [("keyword rule (no AI)", keyword.predict(ev)),
                        ("name model", bundle["name_to_grade"].predict(ev))]:
        idx = np.array([" ABCDE".index(g) for g in pred]) - np.array([" ABCDE".index(g) for g in truth])
        print(f"{label:22s} exact {np.mean(idx == 0):.0%}   within one {np.mean(abs(idx) <= 1):.0%}")


if __name__ == "__main__":
    {"pick": pick, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
