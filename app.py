"""Streamlit demo: a barcode or a product name in, a predicted environmental grade (A–E) out."""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # so joblib can unpickle Featurizer

GRADES = ["A", "B", "C", "D", "E"]
COLORS = {"A": "#1e8f4e", "B": "#7ac142", "C": "#f2c12e", "D": "#ef7d1a", "E": "#d7301f",
          "?": "#8a8f98"}
# Typed-name examples that the model grades confidently and plausibly (checked 2 Dec)
EXAMPLE_NAMES = ["Gazpacho", "Pan de molde", "Galletas maría", "Queso Burgos",
                 "Chorizo picante", "Café molido", "Bebida de avena"]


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


def grade_scale(highlight: list[str], sure: bool) -> str:
    """A–E label strip, like the one on the pack. Highlighted grades pop out, others fade."""
    cells = []
    for g in GRADES:
        on = g in highlight
        size = 64 if on and sure else 48
        style = (f"background:{COLORS[g]};color:white;font-weight:700;"
                 f"font-size:{size * 0.5:.0f}px;width:{size}px;height:{size}px;"
                 f"display:flex;align-items:center;justify-content:center;border-radius:12px;"
                 f"opacity:{1 if on else 0.18};transition:all .2s;")
        if on and not sure:
            style += "outline:3px dashed #8a8f98;outline-offset:3px;"
        if on and sure:
            style += "box-shadow:0 4px 14px rgba(0,0,0,.25);"
        cells.append(f"<div style='{style}'>{g}</div>")
    return ("<div style='display:flex;gap:10px;align-items:center;margin:8px 0 4px'>"
            + "".join(cells) + "</div>")


def proba_chart(classes, proba, threshold: float) -> alt.LayerChart:
    df = pd.DataFrame({"grade": classes, "probability": proba})
    bars = alt.Chart(df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("grade:N", sort=GRADES, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("probability:Q", title=None, axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("grade:N", scale=alt.Scale(domain=GRADES,
                                                   range=[COLORS[g] for g in GRADES]),
                        legend=None),
        tooltip=[alt.Tooltip("grade:N"), alt.Tooltip("probability:Q", format=".0%")],
    )
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        strokeDash=[4, 4], color="#8a8f98").encode(y="t:Q")
    return (bars + rule).properties(height=200)


def show(classes, proba, basis, category, threshold, title, subtitle="", official=None):
    order = proba.argsort()[::-1]
    pred, conf, second = classes[order[0]], proba[order[0]], classes[order[1]]
    sure = conf >= threshold
    with st.container(border=True):
        st.subheader(title)
        if subtitle:
            st.caption(subtitle)
        st.html(grade_scale([pred] if sure else [pred, second], sure))
        if sure:
            st.success(f"Predicted grade **{pred}**, {conf:.0%} confident.",
                       icon=":material/eco:")
        else:
            # Below the cut-off the model is wrong too often: say so instead of guessing
            st.warning(f"Not sure: probably **{pred}** or **{second}** "
                       f"(only {conf:.0%} confident).", icon=":material/help:")
        with st.container(horizontal=True):
            st.metric("Confidence", f"{conf:.0%}", border=True,
                      help=f"We only show a grade at {threshold:.0%} or more.")
            st.metric("Official Green-Score", official or "None", border=True,
                      help="What Open Food Facts says, when the product has one.")
        st.altair_chart(proba_chart(classes, proba, threshold),
                        alt=f"Probability of each grade; the dashed line is the "
                            f"{threshold:.0%} threshold")
        st.caption(f":material/info: Based on: {basis}")
        if category:
            st.caption(f":material/category: Closest category from the name: "
                       f"`{category.split(':', 1)[-1]}`")


st.set_page_config(page_title="Green Scanner", page_icon=":material/eco:")

products, bundle, metrics = load()
threshold = bundle.get("threshold", 0.5)
hidden = metrics["category_hidden"]

st.title("Green Scanner", icon=":material/eco:")
st.markdown("An environmental grade (A–E) for food sold in Spain that has none, learned from "
            "Open Food Facts products that already have a Green-Score.")
st.markdown(f":green-badge[:material/check: {hidden['name_to_grade']['accuracy']:.0%} exact "
            f"from the name alone] "
            f":blue-badge[{hidden['name_to_grade']['within_one_grade']:.0%} within one grade] "
            f":gray-badge[vs {hidden['majority_class']['accuracy']:.0%} by guessing]")

scan, typed = st.tabs([":material/barcode_scanner: Scan a barcode",
                       ":material/edit: Type a product name"])

with scan:
    demo = read_csv("demo_barcodes.csv")
    picks = {}
    if demo is not None and len(demo):
        picks = {f"{r.product_name}" + (f" · {r.brands}" if isinstance(r.brands, str) else ""):
                 r.code for r in demo.itertuples()}
        pick = st.pills("Try a product that has no score and no category", list(picks),
                        key="demo_pick")
    else:
        pick = None
    code = st.text_input("Or type a barcode", placeholder="e.g. 8436556380419").strip()
    code = code or picks.get(pick, "")
    if code:
        if code not in products.index:
            st.error("Not in our Open Food Facts sample for Spain. "
                     "Try the 'Type a product name' tab instead.", icon=":material/search_off:")
        else:
            row = products.loc[[code]]
            official = row["grade"].iloc[0] if isinstance(row["grade"].iloc[0], str) else None
            subtitle = f"{row['brands'].iloc[0] or 'No brand'} · barcode {code}"
            show(*predict(bundle, row), threshold, row["product_name"].iloc[0] or "(no name)",
                 subtitle, official)

with typed:
    example = st.pills("Try an example", EXAMPLE_NAMES, key="name_pick")
    name = st.text_input("Product name", placeholder="e.g. Bebida de avena sin azúcar",
                         help="Any product, even one that is not in Open Food Facts. Spanish, "
                              "Catalan or English, as it reads on the pack.").strip()
    name = name or example or ""
    if name:
        row = pd.DataFrame({"product_name": [name], "brands": [""]})
        show(*predict_from_name(bundle, row), threshold, name, "Typed by you")

with st.expander("How good is it, and what is faked?", icon=":material/fact_check:"):
    st.markdown(f"**Products with no category** (the real case), {metrics['n_test']:,} unseen "
                "Spanish products with a known grade:")
    rows = [("Guessing the most common grade", hidden["majority_class"]),
            ("Keyword rule on the name (no AI)", hidden.get("name_keyword_rule")),
            ("Our name model", hidden["name_to_grade"])]
    with st.container(horizontal=True):
        for label, m in rows:
            if m:
                st.metric(label, f"{m['accuracy']:.0%}", border=True,
                          help=f"Exact grade. Within one grade: {m['within_one_grade']:.0%}.")
    if "confidence" in metrics:
        c = metrics["confidence"]
        st.markdown(f"We show a grade when the model is at least {c['threshold']:.0%} confident "
                    f"({c['share_shown_as_sure']:.0%} of products); then it is right "
                    f"{c['accuracy_when_sure']:.0%} of the time. Otherwise we say 'not sure'.")
    groups = read_csv("error_by_group.csv")
    if groups is not None:
        st.markdown("**Where to trust it least** (by food group):")
        st.dataframe(
            groups, hide_index=True, alt="Name-model accuracy by food group",
            column_config={
                "group": st.column_config.TextColumn("Food group"),
                "n": st.column_config.NumberColumn("Products"),
                "accuracy": st.column_config.ProgressColumn(
                    "Exact grade", format="percent", min_value=0, max_value=1),
                "within_one_grade": st.column_config.ProgressColumn(
                    "Within one grade", format="percent", min_value=0, max_value=1),
            })
    st.markdown("**Not real yet:** calibrated confidence and a test on truly unscored products. "
                "The data is a 13,000-product sample balanced across grades (about 2,000 each), "
                "not the full Open Food Facts export. Fresh, loose produce is rare in it because "
                "it usually has no barcode.")
