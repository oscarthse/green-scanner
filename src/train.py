"""Clean the Spain subset, train the rule baseline and the model, evaluate both.

Outputs:
  data/products.parquet   cleaned products (lookup table for the app)
  models/model.joblib     featurizer, gradient boosting model, name models
  reports/metrics.json    accuracy with category known and with category hidden
  reports/error_by_group.csv     name-model accuracy per food group (category hidden)
  reports/confidence.csv         name-model accuracy by confidence band (category hidden)
  reports/demo_barcodes.csv      unscored products to try at the expo
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict

from baseline import CategoryRule, NameKeywordRule
from features import GRADES, Featurizer, to_grade
from groups import food_group
from name_model import NameToCategory, NameToGrade, name_text, text_classifier

# Below this share of correct answers we would rather say "not sure".
TARGET_ACCURACY = 0.80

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


def pick_threshold(train: pd.DataFrame) -> float:
    """Lowest confidence at which the name model is right >= TARGET_ACCURACY of the time.

    Chosen on out-of-fold predictions on the TRAINING set, so the test set
    is never used to tune it.
    """
    proba = cross_val_predict(text_classifier(), name_text(train), train["grade"],
                              groups=name_text(train), cv=GroupKFold(n_splits=5),
                              method="predict_proba")
    classes = np.array(sorted(train["grade"].unique()))
    conf, correct = proba.max(axis=1), classes[proba.argmax(axis=1)] == train["grade"].to_numpy()
    for t in np.arange(0.30, 0.96, 0.05):
        keep = conf >= t
        if keep.mean() > 0 and correct[keep].mean() >= TARGET_ACCURACY:
            return round(float(t), 2)
    return 0.95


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
    keyword = NameKeywordRule().fit(train)
    threshold = pick_threshold(train)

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
            "name_keyword_rule": scores(test["grade"], keyword.predict(hidden)),
            "model_without_category": scores(test["grade"], model.predict(feat.transform(hidden))),
            "name_to_grade": scores(test["grade"], name_grade.predict(hidden)),
            "name_to_category_to_rule": scores(test["grade"], name_cat.predict(hidden)),
        },
    }
    true_cat = test["categories_tags"].map(rule.category)
    metrics["category_hidden"]["name_to_category_exact_match"] = round(
        float((name_cat.predict_category(hidden) == true_cat).mean()), 3)

    (ROOT / "reports").mkdir(exist_ok=True)

    # Confidence: how often the name model is right when it is sure vs not sure
    proba = name_grade.predict_proba(hidden)
    conf = proba.max(axis=1)
    pred = name_grade.classes_[proba.argmax(axis=1)]
    right = pred == test["grade"].to_numpy()
    sure = conf >= threshold
    metrics["confidence"] = {
        "threshold": threshold,
        "share_shown_as_sure": round(float(sure.mean()), 3),
        "accuracy_when_sure": round(float(right[sure].mean()), 3) if sure.any() else None,
        "accuracy_when_not_sure": round(float(right[~sure].mean()), 3) if (~sure).any() else None,
    }
    bands = pd.cut(conf, [0, .3, .4, .5, .6, .7, .8, .9, 1.0])
    (pd.DataFrame({"band": bands, "right": right}).groupby("band", observed=True)["right"]
       .agg(n="size", accuracy="mean").round(3).reset_index()
       .assign(band=lambda d: d["band"].astype(str)))\
        .to_csv(ROOT / "reports" / "confidence.csv", index=False)

    # Error analysis: where the name model should not be trusted
    groups = true_cat.map(food_group)
    t_idx = test["grade"].map(GRADES.index).to_numpy()
    p_idx = np.array([GRADES.index(g) for g in pred])
    by_group = pd.DataFrame({"group": groups.to_numpy(), "exact": right,
                             "within_one": abs(t_idx - p_idx) <= 1})
    (by_group.groupby("group").agg(n=("exact", "size"), accuracy=("exact", "mean"),
                                   within_one_grade=("within_one", "mean"))
       .round(3).sort_values("accuracy").reset_index()
       .to_csv(ROOT / "reports" / "error_by_group.csv", index=False))
    print(json.dumps(metrics, indent=2))
    print(pd.read_csv(ROOT / "reports" / "error_by_group.csv").to_string(index=False))

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"featurizer": feat, "model": model, "name_to_grade": name_grade,
                 "name_to_category": name_cat, "threshold": threshold},
                ROOT / "models" / "model.joblib")
    demo_barcodes(df, name_grade, threshold)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    df.reset_index().to_parquet(ROOT / "data" / "products.parquet")


def demo_barcodes(df: pd.DataFrame, name_grade: NameToGrade, threshold: float) -> None:
    """Unscored products with no category where the name model is sure: up to 2 per grade."""
    pool = df[df["grade"].isna() & (df["categories_tags"].map(len) == 0)
              & df["product_name"].fillna("").str.len().gt(3)]
    if pool.empty:
        return
    proba = name_grade.predict_proba(pool)
    pool = pool.assign(predicted=name_grade.classes_[proba.argmax(axis=1)],
                       confidence=proba.max(axis=1).round(2))
    picks = (pool[pool["confidence"] >= threshold].sort_values("confidence", ascending=False)
             .drop_duplicates("product_name").groupby("predicted").head(2).sort_values("predicted"))
    picks.reset_index()[["code", "product_name", "brands", "predicted", "confidence"]]\
        .to_csv(ROOT / "reports" / "demo_barcodes.csv", index=False)


if __name__ == "__main__":
    main()
