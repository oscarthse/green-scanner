"""Clean the Spain subset, train the rule baseline and the model, evaluate both.

  python src/train.py                       model v1: the 12.6k API sample (as before)
  python src/train.py --raw data/off_es_full.parquet --tag v2 \\
      --max-features 60000 --min-n 20 --multilingual --require-name --words --alpha 3e-6
                                            model v2: the full Hugging Face export

Outputs (<sfx> is "" for v1, "_v2" for --tag v2; <reports> is reports/ or reports/<tag>/):
  data/products<sfx>.parquet     cleaned products (lookup table for the app)
  models/model<sfx>.joblib       featurizer, gradient boosting model, name models
  <reports>/metrics.json         accuracy with category known and with category hidden
  <reports>/error_by_group.csv   name-model accuracy per food group (category hidden)
  <reports>/confidence.csv       name-model accuracy by confidence band (category hidden)
  <reports>/demo_barcodes.csv    unscored products to try at the expo

--multilingual  every language's name of a TRAINING product becomes an extra training row
                (needs the `names` column of the hf export); the split is made on products
                first, so no product's names are on both sides. Test metrics use the
                primary (Spanish-first) name as before, plus a separate English-name test.
--calibrate     temperature-scaled probabilities, fitted on out-of-fold training scores. Not used
                for the final v2: with --words the raw probabilities are already better calibrated
                (error 0.011 vs 0.023 with the temperature).
--require-name  drop scored products without a name (v1 kept them).
"""
import argparse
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
from name_model import NameToCategory, NameToGrade, name_text, softmax_t, text_classifier

# Below this share of correct answers we would rather say "not sure".
TARGET_ACCURACY = 0.80

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "off_es.parquet"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["code"]).drop_duplicates("code").set_index("code")
    # the full export has missing lists (None) where the API sample has empty ones
    for c in [c for c in df.columns if c.endswith("_tags")]:
        df[c] = df[c].map(lambda x: list(x) if x is not None and not isinstance(x, float) else [])
    df["grade"] = df["environmental_score_grade"].map(to_grade)
    return df


def scores(y_true, y_pred) -> dict:
    t = np.array([GRADES.index(g) for g in y_true])
    p = np.array([GRADES.index(g) for g in y_pred])
    return {"accuracy": round(float((t == p).mean()), 3),
            "within_one_grade": round(float((abs(t - p) <= 1).mean()), 3)}


def ece(proba: np.ndarray, classes: np.ndarray, y, bins: int = 10) -> float:
    """Expected calibration error: average gap between confidence and accuracy, in 10 bins."""
    conf = proba.max(axis=1)
    right = classes[proba.argmax(axis=1)] == np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(right[m].mean() - conf[m].mean())
    return round(float(total), 3)


def name_rows(products: pd.DataFrame, multilingual: bool) -> pd.DataFrame:
    """One row per (product, name). Without --multilingual: the primary name only."""
    base = products[["product_name", "brands", "grade"]].assign(product=products.index, lang="primary")
    if not multilingual or "names" not in products:
        return base
    extra = []
    for code, names, brand, grade, primary in zip(products.index, products["names"], products["brands"],
                                                  products["grade"], products["product_name"]):
        seen = {str(primary).strip().lower()}
        for n in (names if names is not None else []):
            text = str(n.get("text") or "").strip()
            if text and text.lower() not in seen:
                seen.add(text.lower())
                extra.append((text, brand, grade, code, n.get("lang") or "?"))
    extra = pd.DataFrame(extra, columns=["product_name", "brands", "grade", "product", "lang"])
    return pd.concat([base, extra], ignore_index=True)


def oof_scores(rows: pd.DataFrame, config: dict, by_product: bool) -> np.ndarray:
    """Out-of-fold decision scores on the TRAINING rows.

    Grouped by product when one product has several names (--multilingual), else by
    name + brand exactly as in v1."""
    groups = rows["product"] if by_product else name_text(rows)
    return cross_val_predict(text_classifier(**config), name_text(rows), rows["grade"],
                             groups=groups, cv=GroupKFold(n_splits=5), method="decision_function")


def pick_threshold(proba: np.ndarray, classes: np.ndarray, y) -> float:
    """Lowest confidence at which the name model is right >= TARGET_ACCURACY of the time.

    Chosen on out-of-fold predictions on the TRAINING set, so the test set
    is never used to tune it.
    """
    conf, correct = proba.max(axis=1), classes[proba.argmax(axis=1)] == np.asarray(y)
    for t in np.arange(0.30, 0.96, 0.05):
        keep = conf >= t
        if keep.mean() > 0 and correct[keep].mean() >= TARGET_ACCURACY:
            return round(float(t), 2)
    return 0.95


def ovr_normalise(s: np.ndarray) -> np.ndarray:
    """What SGDClassifier.predict_proba does with one-vs-rest log-loss scores."""
    p = 1 / (1 + np.exp(-s))
    return p / p.sum(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-features", type=int, default=None)
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--multilingual", action="store_true")
    ap.add_argument("--require-name", action="store_true")
    ap.add_argument("--words", action="store_true", help="name model: char 1-5 + words 1-2")
    ap.add_argument("--alpha", type=float, default=1e-5, help="name model regularisation")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    reports = ROOT / "reports" / args.tag if args.tag else ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    df = clean(pd.read_parquet(ROOT / args.raw if not args.raw.is_absolute() else args.raw))
    labelled = df[df["grade"].notna()]
    if args.require_name:  # v2: a name-based model needs a name (v1 kept every scored product)
        labelled = labelled[labelled["product_name"].fillna("").str.len().gt(0)]
    print(f"{len(df):,} Spanish products, {len(labelled):,} with a grade and a name "
          f"({len(labelled) / len(df):.0%})")
    print("grade distribution:", labelled["grade"].value_counts().sort_index().to_dict())

    # 15% of products share name + brand with another barcode; keep each such
    # group on one side of the split so the test set has only unseen products
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(split.split(labelled, groups=name_text(labelled)))
    train, test = labelled.iloc[train_idx], labelled.iloc[test_idx]

    rule = CategoryRule(min_n=args.min_n).fit(train)
    feat = Featurizer().fit(train)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=42)
    model.fit(feat.transform(train), train["grade"])

    rows = name_rows(train, args.multilingual)
    print(f"name model: {len(rows):,} training names for {len(train):,} products "
          f"({rows['lang'].value_counts().head(6).to_dict()})")
    # with --words the grade model has no vocabulary cap (it is not limited to uint16 indices);
    # --max-features still caps the category model, whose browser copy needs them
    name_grade = NameToGrade(None if args.words else args.max_features, args.words, args.alpha).fit(rows)
    name_cat = NameToCategory(rule, args.max_features).fit(train)
    keyword = NameKeywordRule().fit(train)

    # Out-of-fold scores on the training names: calibration and the "not sure" threshold
    oof = oof_scores(rows, name_grade.config(), args.multilingual)
    classes = name_grade.classes_
    primary = (rows["lang"] == "primary").to_numpy()
    if args.calibrate:
        name_grade.calibrate(oof, rows["grade"])
        oof_proba = softmax_t(oof, name_grade.temperature)
    else:
        oof_proba = ovr_normalise(oof)
    threshold = pick_threshold(oof_proba[primary], classes, rows["grade"][primary])

    # 87% of unscored products have no category: simulate that on the test set
    hidden = test.assign(categories_tags=[[]] * len(test), food_groups_tags=[[]] * len(test))
    majority = [train["grade"].mode()[0]] * len(test)
    metrics = {
        "data": str(args.raw), "tag": args.tag or "v1",
        "n_train": len(train),
        "n_test": len(test),
        "n_train_names": len(rows),
        "grade_distribution_test": test["grade"].value_counts().sort_index().to_dict(),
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

    # Confidence: how often the name model is right when it is sure vs not sure
    proba = name_grade.predict_proba(hidden)
    raw_proba = ovr_normalise(name_grade.decision_function(hidden))
    conf = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    right = pred == test["grade"].to_numpy()
    sure = conf >= threshold
    metrics["confidence"] = {
        "threshold": threshold,
        "calibrated": bool(args.calibrate),
        "temperature": round(float(getattr(name_grade, "temperature", 0) or 0), 3) or None,
        "share_shown_as_sure": round(float(sure.mean()), 3),
        "accuracy_when_sure": round(float(right[sure].mean()), 3) if sure.any() else None,
        "accuracy_when_not_sure": round(float(right[~sure].mean()), 3) if (~sure).any() else None,
        "calibration_error_before": ece(raw_proba, classes, test["grade"]),
        "calibration_error_after": ece(proba, classes, test["grade"]),
    }

    # English names of TEST products (only with --multilingual data): a real English test
    if "names" in test:
        en = name_rows(test, True)
        en = en[en["lang"] == "en"]
        if len(en):
            metrics["english_names_test"] = {"n": len(en), **scores(en["grade"], name_grade.predict(en))}

    bands = pd.cut(conf, [0, .3, .4, .5, .6, .7, .8, .9, 1.0])
    (pd.DataFrame({"band": bands, "right": right}).groupby("band", observed=True)["right"]
       .agg(n="size", accuracy="mean").round(3).reset_index()
       .assign(band=lambda d: d["band"].astype(str)))\
        .to_csv(reports / "confidence.csv", index=False)

    # Error analysis: where the name model should not be trusted
    groups = true_cat.map(food_group)
    t_idx = test["grade"].map(GRADES.index).to_numpy()
    p_idx = np.array([GRADES.index(g) for g in pred])
    by_group = pd.DataFrame({"group": groups.to_numpy(), "exact": right,
                             "within_one": abs(t_idx - p_idx) <= 1})
    (by_group.groupby("group").agg(n=("exact", "size"), accuracy=("exact", "mean"),
                                   within_one_grade=("within_one", "mean"))
       .round(3).sort_values("accuracy").reset_index()
       .to_csv(reports / "error_by_group.csv", index=False))
    print(json.dumps(metrics, indent=2))
    print(pd.read_csv(reports / "error_by_group.csv").to_string(index=False))

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"featurizer": feat, "model": model, "name_to_grade": name_grade,
                 "name_to_category": name_cat, "threshold": threshold},
                ROOT / "models" / f"model{sfx}.joblib")
    demo_barcodes(df, name_grade, threshold, reports)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    df.drop(columns=[c for c in ("names",) if c in df]).reset_index().to_parquet(
        ROOT / "data" / f"products{sfx}.parquet")


def demo_barcodes(df: pd.DataFrame, name_grade: NameToGrade, threshold: float, reports: Path) -> None:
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
        .to_csv(reports / "demo_barcodes.csv", index=False)


if __name__ == "__main__":
    main()
