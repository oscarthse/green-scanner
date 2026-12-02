"""Streamlit demo: a barcode or a product name in, a predicted environmental grade (A–E) out."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # so joblib can unpickle Featurizer

COLORS = {"A": "#1e8f4e", "B": "#7ac142", "C": "#f2c12e", "D": "#ef7d1a", "E": "#d7301f",
          "?": "#8a8f98"}


@st.cache_resource
def load():
    products = pd.read_parquet(ROOT / "data" / "products.parquet").set_index("code")
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return products, bundle, metrics


def read_csv(name: str) -> pd.DataFrame | None:
    path = ROOT / "reports" / name
    return pd.read_csv(path, dtype={"code": str}) if path.exists() else None


def predict(bundle, row: pd.DataFrame):
    """Full model when the product has a category; name model when it does not."""
    if len(row["categories_tags"].iloc[0]):
        model = bundle["model"]
        proba = model.predict_proba(bundle["featurizer"].transform(row))[0]
        return model.classes_, proba, "category, packaging, origin and labels", None
    return predict_from_name(bundle, row)


def predict_from_name(bundle, row: pd.DataFrame):
    model = bundle["name_to_grade"]
    proba = model.predict_proba(row)[0]
    category = bundle["name_to_category"].predict_category(row)[0]
    return model.classes_, proba, "product name only (no category in OFF)", category


def badge(grade: str, label: str) -> str:
    return (f"<div style='display:inline-block;margin-right:24px;text-align:center'>"
            f"<div style='font-size:56px;font-weight:700;color:white;background:{COLORS[grade]};"
            f"width:96px;border-radius:12px'>{grade}</div><div>{label}</div></div>")


def show(classes, proba, basis, category, threshold, official=None):
    order = proba.argsort()[::-1]
    pred, conf = classes[order[0]], proba[order[0]]
    if conf >= threshold:
        html = badge(pred, f"predicted · {conf:.0%} confident")
    else:
        # Below the cut-off the model is wrong too often: say so instead of guessing
        second = classes[order[1]]
        html = badge("?", f"not sure · probably {pred} or {second}")
    if official:
        html += badge(official, "official Green-Score")
    st.markdown(html, unsafe_allow_html=True)
    st.caption(f"Based on: {basis}")
    if category:
        st.caption(f"Closest category from the name: `{category.split(':', 1)[-1]}`")
    st.bar_chart(pd.Series(proba, index=classes, name="probability"))


st.set_page_config(page_title="Green Scanner", page_icon="🌱")
st.title("🌱 Green Scanner")
st.caption("An environmental grade (A–E) for food sold in Spain that has none, learned from "
           "Open Food Facts products that already have a Green-Score.")

products, bundle, metrics = load()
threshold = bundle.get("threshold", 0.5)

scan, typed = st.tabs(["Scan a barcode", "Type a product name"])

with scan:
    demo = read_csv("demo_barcodes.csv")
    if demo is not None and len(demo):
        st.write("Try a product that has no score and no category:")
        st.dataframe(demo[["code", "product_name", "brands"]], hide_index=True,
                     use_container_width=True)
    code = st.text_input("Barcode").strip()
    if code:
        if code not in products.index:
            st.error("Not in our Open Food Facts sample for Spain. "
                     "Try the 'Type a product name' tab instead.")
        else:
            row = products.loc[[code]]
            st.subheader(row["product_name"].iloc[0] or "(no name)")
            st.write(row["brands"].iloc[0] or "")
            official = row["grade"].iloc[0] if isinstance(row["grade"].iloc[0], str) else None
            show(*predict(bundle, row), threshold, official)

with typed:
    st.write("Any product, even one that is not in Open Food Facts. "
             "Spanish, Catalan or English, as it reads on the pack.")
    name = st.text_input("Product name", placeholder="e.g. Bebida de avena sin azúcar").strip()
    if name:
        row = pd.DataFrame({"product_name": [name], "brands": [""]})
        show(*predict_from_name(bundle, row), threshold)

with st.expander("How good is it, and what is faked?"):
    hidden = metrics["category_hidden"]
    rows = [("Always guess the most common grade", hidden["majority_class"]),
            ("Keyword rule on the name (no AI)", hidden.get("name_keyword_rule")),
            ("Our name model", hidden["name_to_grade"])]
    st.write(f"**Products with no category** (the real case), {metrics['n_test']:,} unseen "
             "Spanish products with a known grade:")
    st.table(pd.DataFrame(
        [(label, f"{m['accuracy']:.0%}", f"{m['within_one_grade']:.0%}") for label, m in rows if m],
        columns=["Method", "Exact grade", "Within one grade"]))
    if "confidence" in metrics:
        c = metrics["confidence"]
        st.write(f"We show a grade when the model is at least {c['threshold']:.0%} confident "
                 f"({c['share_shown_as_sure']:.0%} of products); then it is right "
                 f"{c['accuracy_when_sure']:.0%} of the time. Otherwise we say 'not sure'.")
    groups = read_csv("error_by_group.csv")
    if groups is not None:
        st.write("**Where to trust it least** (by food group):")
        st.dataframe(groups, hide_index=True, use_container_width=True)
    st.write("**Not real yet:** calibrated confidence and a test on truly unscored products. "
             "The data is a 13,000-product sample balanced across grades (about 2,000 each), "
             "not the full Open Food Facts export. Fresh, loose produce is rare in it because "
             "it usually has no barcode.")
