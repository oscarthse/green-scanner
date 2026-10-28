"""Clean the Spain subset, train the rule baseline and the model, evaluate both.

Outputs:
  data/products.parquet   cleaned products (lookup table for the app)
  models/model.joblib     featurizer + gradient boosting model
  reports/metrics.json    accuracy of rule baseline vs model on held-out products
"""
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from features import GRADES, Featurizer, as_list, to_grade

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "off_es.parquet"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["code"]).drop_duplicates("code").set_index("code")
    df["grade"] = df["environmental_score_grade"].map(to_grade)
    return df


class CategoryRule:
    """Most common grade of the most specific category seen at least `min_n` times."""

    def __init__(self, min_n: int = 5):
        self.min_n = min_n

    def fit(self, df: pd.DataFrame) -> "CategoryRule":
        by_cat: dict[str, Counter] = {}
        for cats, g in zip(df["categories_tags"], df["grade"]):
            for c in as_list(cats):
                by_cat.setdefault(c, Counter())[g] += 1
        self.mode = {c: cnt.most_common(1)[0][0] for c, cnt in by_cat.items()
                     if sum(cnt.values()) >= self.min_n}
        self.size = {c: sum(by_cat[c].values()) for c in self.mode}
        self.fallback = df["grade"].mode()[0]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = []
        for cats in df["categories_tags"]:
            known = [c for c in as_list(cats) if c in self.mode]
            out.append(self.mode[min(known, key=self.size.get)] if known else self.fallback)
        return np.array(out)


def scores(y_true, y_pred) -> dict:
    t = np.array([GRADES.index(g) for g in y_true])
    p = np.array([GRADES.index(g) for g in y_pred])
    return {"accuracy": round(float((t == p).mean()), 3),
            "within_one_grade": round(float((abs(t - p) <= 1).mean()), 3)}


def main() -> None:
    df = clean(pd.read_parquet(RAW))
    labelled = df[df["grade"].notna()]
    print(f"{len(df):,} Spanish products, {len(labelled):,} with a grade "
          f"({len(labelled) / len(df):.0%})")
    print("grade distribution:", labelled["grade"].value_counts().sort_index().to_dict())

    train, test = train_test_split(labelled, test_size=0.2, random_state=42,
                                   stratify=labelled["grade"])

    rule = CategoryRule().fit(train)
    feat = Featurizer().fit(train)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=42)
    model.fit(feat.transform(train), train["grade"])

    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "majority_class": scores(test["grade"], [train["grade"].mode()[0]] * len(test)),
        "category_rule": scores(test["grade"], rule.predict(test)),
        "model": scores(test["grade"], model.predict(feat.transform(test))),
    }
    print(json.dumps(metrics, indent=2))

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump({"featurizer": feat, "model": model}, ROOT / "models" / "model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    df.reset_index().to_parquet(ROOT / "data" / "products.parquet")


if __name__ == "__main__":
    main()
