"""Clean the Spain subset, train the rule baseline and the model, evaluate both.

Outputs:
  data/products.parquet   cleaned products (lookup table for the app)
  models/model.joblib     featurizer, gradient boosting model, name models
  reports/metrics.json    accuracy with category known and with category hidden
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit

from baseline import CategoryRule
from features import GRADES, Featurizer, to_grade
from name_model import NameToCategory, NameToGrade, name_text

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "off_es.parquet"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["code"]).drop_duplicates("code").set_index("code")
    df["grade"] = df["environmental_score_grade"].map(to_grade)
    return df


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

    # 15% of products share name + brand with another barcode; keep each such
    # group on one side of the split so the test set has only unseen products
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(labelled, groups=name_text(labelled)))
    train, test = labelled.iloc[train_idx], labelled.iloc[test_idx]

    rule = CategoryRule().fit(train)
    feat = Featurizer().fit(train)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=42)
    model.fit(feat.transform(train), train["grade"])

    name_grade = NameToGrade().fit(train)
    name_cat = NameToCategory(rule).fit(train)

    # 87% of unscored products have no category: simulate that on the test set
    hidden = test.assign(categories_tags=[[]] * len(test), food_groups_tags=[[]] * len(test))
    majority = [train["grade"].mode()[0]] * len(test)
    metrics = {
        "n_train": len(train),
        "n_test": len(test),
        "with_category": {
            "majority_class": scores(test["grade"], majority),
            "category_rule": scores(test["grade"], rule.predict(test)),
            "model": scores(test["grade"], model.predict(feat.transform(test))),
        },
        "category_hidden": {
            "majority_class": scores(test["grade"], majority),
            "model_without_category": scores(test["grade"], model.predict(feat.transform(hidden))),
            "name_to_grade": scores(test["grade"], name_grade.predict(hidden)),
            "name_to_category_to_rule": scores(test["grade"], name_cat.predict(hidden)),
        },
    }
    true_cat = test["categories_tags"].map(rule.category)
    metrics["category_hidden"]["name_to_category_exact_match"] = round(
        float((name_cat.predict_category(hidden) == true_cat).mean()), 3)
    print(json.dumps(metrics, indent=2))

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump({"featurizer": feat, "model": model, "name_to_grade": name_grade,
                 "name_to_category": name_cat}, ROOT / "models" / "model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    df.reset_index().to_parquet(ROOT / "data" / "products.parquet")


if __name__ == "__main__":
    main()
