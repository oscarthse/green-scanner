"""Export the trained models and product table for the browser app in web/.

  python scripts/export_web.py              → web/data/*     (model v1)
  python scripts/export_web.py --tag v2     → web/data_v2/*  (model v2; open the app with ?data=v2)

The name → grade model (TF-IDF char n-grams + SGD logistic) is exported in full,
so the browser reproduces it exactly (checked by scripts/parity_test.mjs).
Barcode products are predicted HERE with the app's own logic (full model when
the product has a category), so the browser just looks them up.
The name → category model (718 classes) is too big for a phone, so only its
800 largest weights per category are kept: it agrees with the full model on
94.7% of names. It is used only for "closest category" and greener swaps on
typed names, never for the grade.
"""
import base64
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from name_model import name_text  # noqa: E402

OUT = ROOT / "web" / "data"      # --tag v2 → web/data_v2
REPORTS = ROOT / "reports"       # --tag v2 → reports/v2
SFX = ""                         # --tag v2 → "_v2" (models/model_v2.joblib, data/products_v2.parquet)
TOP_K = 800          # weights kept per category in the pruned category model (v1: 95.2% agreement)
TOP_K_V2 = 2000      # v2 has ~1,040 categories: 800 gave 89.8%, 2000 gives ~94% (~17 MB)
SWAPS_PER_CAT = 12   # better-graded candidates kept per category


def txt(x) -> str:
    """Text field for the browser: missing values (None or pandas NaN) become ""."""
    return x if isinstance(x, str) else ""


def r(x, nd=6):
    return float(f"{x:.{nd}g}")


def export_grade_model(bundle) -> None:
    clf = bundle["name_to_grade"].clf
    vec, sgd = clf.steps[0][1], clf.steps[1][1]
    vocab = [None] * len(vec.vocabulary_)
    for gram, i in vec.vocabulary_.items():
        vocab[i] = gram
    p = vec.get_params()
    assert p["analyzer"] == "char_wb" and p["sublinear_tf"] and p["norm"] == "l2"
    json.dump({
        "classes": list(sgd.classes_), "threshold": bundle["threshold"],
        "ngram_range": list(p["ngram_range"]), "vocab": vocab,
        "idf": [r(v) for v in vec.idf_],
        "coef": [[r(v) for v in row] for row in sgd.coef_],
        "intercept": [r(v) for v in sgd.intercept_],
        # v2: probabilities = softmax(scores / temperature); absent = one-vs-rest as in v1
        "temperature": getattr(bundle["name_to_grade"], "temperature", None),
        # v1 learned from mostly Spanish names, so English words are translated first; v2 learned
        # English names itself, and translating made it slightly worse on real English names
        "translate": SFX == "",
    }, (OUT / "grade_model.json").open("w", encoding="utf-8"), ensure_ascii=False)


def export_category_model(bundle) -> None:
    vec, sgd = bundle["name_to_category"].clf.steps[0][1], bundle["name_to_category"].clf.steps[1][1]
    cat_vocab = [None] * len(vec.vocabulary_)
    for gram, i in vec.vocabulary_.items():
        cat_vocab[i] = gram
    assert len(cat_vocab) < 65536, "category vocabulary too big for uint16 indices: lower --max-features"
    idx, w, offsets = [], [], [0]
    for row in sgd.coef_:
        top = np.argsort(-np.abs(row))[:TOP_K if SFX == "" else TOP_K_V2]
        top = top[row[top] != 0]
        idx.append(top.astype(np.uint16))
        w.append(row[top].astype(np.float32))
        offsets.append(offsets[-1] + len(top))
    # base64 text: the artifact host serves no raw binary files
    (OUT / "cat_idx.txt").write_text(base64.b64encode(np.concatenate(idx).tobytes()).decode())
    (OUT / "cat_w.txt").write_text(base64.b64encode(np.concatenate(w).astype("<f4").tobytes()).decode())
    # its OWN vocabulary and idf: it is fitted on a different set of names than the grade model
    json.dump({"labels": [c.split(":", 1)[-1] for c in sgd.classes_],
               "intercept": [r(v) for v in sgd.intercept_], "offsets": offsets,
               "ngram_range": list(vec.get_params()["ngram_range"]), "vocab": cat_vocab,
               "idf": [r(v) for v in vec.idf_]},
              (OUT / "cat_model.json").open("w", encoding="utf-8"), ensure_ascii=False)


def export_products(bundle, products: pd.DataFrame) -> None:
    """Barcode → name, brand, official grade, predicted probabilities, swap category."""
    df = products[products["product_name"].fillna("").str.len() > 0].copy()
    has_cat = df["categories_tags"].map(len) > 0
    proba = np.zeros((len(df), 5))
    m = bundle["model"]
    if has_cat.any():
        proba[has_cat.to_numpy()] = m.predict_proba(bundle["featurizer"].transform(df[has_cat]))
    if (~has_cat).any():
        proba[(~has_cat).to_numpy()] = bundle["name_to_grade"].predict_proba(df[~has_cat])
    assert list(m.classes_) == list(bundle["name_to_grade"].classes_)
    df["cat"] = [c.split(":", 1)[-1] for c in bundle["name_to_category"].predict_category(df)]
    rows = [[code, txt(name), txt(brand), grade if isinstance(grade, str) else "",
             [round(float(v), 3) for v in pr], cat, "full" if hc else "name"]
            for code, name, brand, grade, pr, cat, hc in zip(
                df.index, df["product_name"], df["brands"], df["grade"], proba, df["cat"], has_cat)]
    with (OUT / "products.json").open("w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in rows) + "\n]\n")
    export_swaps(df)


def export_swaps(df: pd.DataFrame) -> None:
    """Per category: scored products whose own name the model also files there, best first.

    Same rule as the Streamlit app: OFF tags are crowdsourced, so a product
    counts for a category only if it is tagged with it AND its name is predicted
    into it (this drops e.g. a tomato sauce tagged "cheeses")."""
    g = df[df["grade"].notna()]
    ok = [("en:" + c) in tags or any(t.split(":", 1)[-1] == c for t in tags)
          for c, tags in zip(g["cat"], g["categories_tags"])]
    g = g[ok].sort_values("grade").drop_duplicates(["cat", "product_name"])
    swaps = {cat: [[txt(n), txt(b), gr] for n, b, gr in
                   zip(x["product_name"], x["brands"], x["grade"])][:SWAPS_PER_CAT]
             for cat, x in g.groupby("cat")}
    json.dump(swaps, (OUT / "swaps.json").open("w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)


def export_cat_grades(bundle, products: pd.DataFrame) -> None:
    """Per category: how many scored products in our data have each official grade A–E."""
    labels = {c.split(":", 1)[-1] for c in bundle["name_to_category"].clf.steps[1][1].classes_}
    g = products[products["grade"].notna()][["grade", "categories_tags"]].explode("categories_tags")
    g = g.dropna(subset=["categories_tags"])
    g["cat"] = g["categories_tags"].str.split(":", n=1).str[-1]
    g = g[g["cat"].isin(labels)]
    counts = g.groupby(["cat", "grade"]).size().unstack(fill_value=0).reindex(columns=list("ABCDE"), fill_value=0)
    json.dump({c: [int(v) for v in row] for c, row in counts.iterrows()},
              (OUT / "cat_grades.json").open("w", encoding="utf-8"), ensure_ascii=False)


def export_meta(products: pd.DataFrame) -> None:
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    groups = pd.read_csv(REPORTS / "error_by_group.csv")
    demo = pd.read_csv(REPORTS / "demo_barcodes.csv", dtype={"code": str})
    json.dump({"metrics": metrics, "groups": groups.to_dict("records"),
               "demo": demo[["code", "product_name", "brands"]].fillna("").to_dict("records"),
               "n_products": int(len(products))},
              (OUT / "meta.json").open("w", encoding="utf-8"), ensure_ascii=False)


def export_parity_sample(bundle, products: pd.DataFrame) -> None:
    """Names + Python probabilities for scripts/parity_test.mjs."""
    s = products[products["product_name"].notna()].sample(2000, random_state=1)
    proba = bundle["name_to_grade"].predict_proba(s)
    cats = bundle["name_to_category"].predict_category(s)
    json.dump([{"text": t, "proba": [float(v) for v in p], "cat": c.split(":", 1)[-1]}
               for t, p, c in zip(name_text(s), proba, cats)],
              (ROOT / "data" / f"parity_sample{SFX}.json").open("w", encoding="utf-8"),
              ensure_ascii=False)


def export_vocab() -> None:
    """English -> Spanish vocabulary (src/en_es.json) and Python translations for the parity test."""
    import shutil
    from translate import to_spanish
    shutil.copy(ROOT / "src" / "en_es.json", OUT / "en_es.json")
    names = ["Chicken breast", "Extra virgin olive oil", "Semi-skimmed milk", "Strawberries", "Cherries",
             "Ground coffee", "Oat flakes", "Fresh eggs", "Vanilla ice cream", "Tuna in oil",
             "Queso Burgos", "Café molido", "Leche entera", "jamón serrano 100% ibérico", "Mini cookies",
             "Sugar free cola", "Peanut-butter crackers", "Hot dog sausages", "Baby food apple", "Rice milk"]
    json.dump([{"text": n, "es": to_spanish(n)} for n in names],
              (ROOT / "data" / "translate_sample.json").open("w", encoding="utf-8"), ensure_ascii=False)


def main() -> None:
    global OUT, REPORTS, SFX
    if "--tag" in sys.argv:  # python scripts/export_web.py --tag v2
        tag = sys.argv[sys.argv.index("--tag") + 1]
        OUT, REPORTS, SFX = ROOT / "web" / f"data_{tag}", ROOT / "reports" / tag, f"_{tag}"
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(ROOT / "models" / f"model{SFX}.joblib")
    products = pd.read_parquet(ROOT / "data" / f"products{SFX}.parquet").set_index("code")
    export_grade_model(bundle)
    export_category_model(bundle)
    export_products(bundle, products)
    export_meta(products)
    export_cat_grades(bundle, products)
    export_parity_sample(bundle, products)
    export_vocab()
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:18s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
