"""Streamlit demo: type a barcode, get a predicted environmental grade (A–E)."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # so joblib can unpickle Featurizer

COLORS = {"A": "#1e8f4e", "B": "#7ac142", "C": "#f2c12e", "D": "#ef7d1a", "E": "#d7301f"}


@st.cache_resource
def load():
    products = pd.read_parquet(ROOT / "data" / "products.parquet").set_index("code")
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return products, bundle, metrics


def predict(bundle, row: pd.DataFrame):
    """Full model when the product has a category; name model when it does not."""
    if len(row["categories_tags"].iloc[0]):
        model = bundle["model"]
        proba = model.predict_proba(bundle["featurizer"].transform(row))[0]
        return model.classes_, proba, "category, packaging, origin and labels", None
    model = bundle["name_to_grade"]
    proba = model.predict_proba(row)[0]
    category = bundle["name_to_category"].predict_category(row)[0]
    return model.classes_, proba, "product name only (no category in OFF)", category


def badge(grade: str, label: str) -> str:
    return (f"<div style='display:inline-block;margin-right:24px;text-align:center'>"
            f"<div style='font-size:56px;font-weight:700;color:white;background:{COLORS[grade]};"
            f"width:96px;border-radius:12px'>{grade}</div><div>{label}</div></div>")


st.set_page_config(page_title="Green Scanner", page_icon="🌱")
st.title("🌱 Green Scanner")
st.caption("Predicts an environmental grade (A–E) for food sold in Spain, "
           "using Open Food Facts products that already have a Green-Score.")

products, bundle, metrics = load()
unlabelled = products[products["grade"].isna()]
has_cat = unlabelled["categories_tags"].map(len).gt(0)
examples = list(unlabelled.index[has_cat][:2]) + list(unlabelled.index[~has_cat][:2])
st.write("Try a product with no score:", ", ".join(f"`{c}`" for c in examples))

code = st.text_input("Barcode").strip()
if code:
    if code not in products.index:
        st.error("Not in our Open Food Facts table (Spain).")
    else:
        row = products.loc[[code]]
        classes, proba, basis, category = predict(bundle, row)
        pred = classes[proba.argmax()]
        st.subheader(row["product_name"].iloc[0] or "(no name)")
        st.write(row["brands"].iloc[0] or "")
        html = badge(pred, f"predicted · {proba.max():.0%} confident")
        if isinstance(row["grade"].iloc[0], str):
            html += badge(row["grade"].iloc[0], "official Green-Score")
        st.markdown(html, unsafe_allow_html=True)
        st.caption(f"Based on: {basis}")
        if category:
            st.caption(f"Closest category from the name: `{category}`")
        st.bar_chart(pd.Series(proba, index=classes, name="probability"))

with st.expander("How good is the model?"):
    st.json(metrics)
