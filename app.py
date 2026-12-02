"""Streamlit demo: a barcode or a product name in, a predicted environmental grade (A–E) out."""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # so joblib can unpickle Featurizer

from translate import to_spanish  # noqa: E402

GRADES = ["A", "B", "C", "D", "E"]
COLORS = {"A": "#1e8f4e", "B": "#7ac142", "C": "#f2c12e", "D": "#ef7d1a", "E": "#d7301f",
          "?": "#8a8f98"}
# Typed-name examples that the model grades confidently and plausibly (checked 2 Dec)
EXAMPLE_NAMES = ["Gazpacho", "Pan de molde", "Galletas maría", "Queso Burgos",
                 "Chorizo picante", "Café molido", "Bebida de avena"]
BADGE = {"A": "green", "B": "green", "C": "yellow", "D": "orange", "E": "red"}
FEEDBACK = ROOT / "feedback" / "expo_feedback.csv"
FEEDBACK_COLS = ["time", "team", "product", "grade_shown", "looked_right", "stuck",
                 "would_use", "change_first"]


@st.cache_resource
def load():
    products = pd.read_parquet(ROOT / "data" / "products.parquet").set_index("code")
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return products, bundle, metrics


@st.cache_resource
def category_index(_products: pd.DataFrame) -> pd.DataFrame:
    """One row per (scored product, category tag), for greener-swap lookups."""
    g = _products[_products["grade"].notna() & _products["product_name"].notna()]
    ex = g[["product_name", "brands", "grade", "categories_tags"]].explode("categories_tags")
    return ex.dropna(subset=["categories_tags"])


def esc(text) -> str:
    """Product names go into Markdown: keep $, * and brackets literal."""
    s = str(text)
    for ch in "\\$*[]_`":
        s = s.replace(ch, "\\" + ch)
    return s


def greener_swaps(category: str | None, grade: str, name: str, n: int = 3) -> pd.DataFrame:
    """Real products in the same category with a better OFFICIAL grade."""
    if not category:
        return pd.DataFrame()
    idx = category_index(products)
    pool = idx[(idx["categories_tags"] == category) & (idx["grade"] < grade)
               & (idx["product_name"].str.lower() != name.lower())]
    pool = pool.sort_values("grade").drop_duplicates("product_name").head(60)
    if pool.empty:
        return pool
    # OFF tags are crowdsourced (a tomato sauce tagged "cheeses"): keep only products whose
    # own name the model also places in this category
    same = bundle["name_to_category"].predict_category(pool) == category
    return pool[same].head(n)


def summarize(classes, proba, threshold):
    order = proba.argsort()[::-1]
    pred, conf, second = classes[order[0]], proba[order[0]], classes[order[1]]
    sure = conf >= threshold
    return pred, conf, second, sure, (pred if sure else f"not sure ({pred}/{second})")


def remember(source: str, product: str, shown: str, conf: float, official=None):
    """Session history of what was tried at the stand (one row per product, not per rerun)."""
    hist = st.session_state.setdefault("history", [])
    st.session_state["last_tried"] = (product, shown)
    if hist and hist[-1]["product"] == product and hist[-1]["source"] == source:
        return
    hist.append({"time": datetime.now().strftime("%H:%M:%S"), "source": source,
                 "product": product, "grade_shown": shown, "confidence": round(float(conf), 2),
                 "official": official or ""})


def save_feedback(row: dict) -> None:
    FEEDBACK.parent.mkdir(exist_ok=True)
    new = not FEEDBACK.exists()
    with FEEDBACK.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FEEDBACK_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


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


def show(classes, proba, basis, category, threshold, title, subtitle="", official=None,
         row=None, source="name"):
    pred, conf, second, sure, shown = summarize(classes, proba, threshold)
    remember(source, title, shown, conf, official)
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

    # Greener swap: real scored products in the same category with a better official grade
    if row is not None:
        cat = category or bundle["name_to_category"].predict_category(row)[0]
        ref = official or pred
        swaps = greener_swaps(cat, ref, title)
        with st.container(border=True):
            st.markdown(f"**:material/swap_horiz: Greener swap** · real products in "
                        f"`{cat.split(':', 1)[-1]}` with a better official grade than {ref}"
                        + ("" if official or sure else " (if it really is a " + ref + ")"))
            if swaps.empty:
                st.caption("None in our sample: this is already among the best graded in its "
                           "category, or the category has no better-graded products.")
            for s in swaps.itertuples():
                brand = f" · {esc(s.brands)}" if isinstance(s.brands, str) and s.brands else ""
                st.markdown(f":{BADGE[s.grade]}-badge[{s.grade}] {esc(s.product_name)}{brand}")


def mini(name: str, threshold: float):
    """Compact card for the compare tab."""
    row = pd.DataFrame({"product_name": [to_spanish(name)], "brands": [""]})
    classes, proba, _, category = predict_from_name(bundle, row)
    pred, conf, second, sure, shown = summarize(classes, proba, threshold)
    remember("compare", name, shown, conf)
    with st.container(border=True):
        st.subheader(name)
        st.html(grade_scale([pred] if sure else [pred, second], sure))
        if sure:
            st.success(f"Grade **{pred}**, {conf:.0%} confident.", icon=":material/eco:")
        else:
            st.warning(f"Not sure: **{pred}** or **{second}** ({conf:.0%}).",
                       icon=":material/help:")
        st.caption(f":material/category: `{category.split(':', 1)[-1]}`")
    return pred, sure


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

scan, typed, compare = st.tabs([":material/barcode_scanner: Scan a barcode",
                                ":material/edit: Type a product name",
                                ":material/compare_arrows: Compare two"])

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
                 subtitle, official, row=row, source="barcode")

with typed:
    example = st.pills("Try an example", EXAMPLE_NAMES, key="name_pick")
    name = st.text_input("Product name", placeholder="e.g. Bebida de avena sin azúcar",
                         help="Any product, even one that is not in Open Food Facts. Spanish "
                              "or English, as it reads on the pack.").strip()
    name = name or example or ""
    if name:
        # English words are translated to Spanish first (src/en_es.json): the model's
        # vocabulary comes from mostly Spanish product names
        es = to_spanish(name)
        row = pd.DataFrame({"product_name": [es], "brands": [""]})
        if es != name.lower().strip():
            st.caption(f":material/translate: Read as: **{esc(es)}**")
        show(*predict_from_name(bundle, row), threshold, name, "Typed by you", row=row,
             source="name")

with compare:
    st.caption("Two products a shopper is choosing between, names as on the pack.")
    left, right = st.columns(2)
    a = left.text_input("First product", placeholder="e.g. Leche entera", key="cmp_a").strip()
    b = right.text_input("Second product", placeholder="e.g. Bebida de avena",
                         key="cmp_b").strip()
    if a and b:
        with left:
            ga, sa = mini(a, threshold)
        with right:
            gb, sb = mini(b, threshold)
        if not (sa and sb):
            st.info("At least one is 'not sure', so we don't pick a winner.",
                    icon=":material/balance:")
        elif ga == gb:
            st.info(f"Same predicted grade ({ga}): no clear environmental difference.",
                    icon=":material/balance:")
        else:
            best, worst = (a, b) if ga < gb else (b, a)
            st.success(f"**{esc(best)}** is likely the lower-impact choice "
                       f"({min(ga, gb)} vs {max(ga, gb)}).", icon=":material/eco:")

with st.expander("Visitor feedback", icon=":material/rate_review:"):
    last_product, last_shown = st.session_state.get("last_tried", ("", ""))
    with st.form("feedback", clear_on_submit=True):
        team = st.text_input("Team or visitor")
        product = st.text_input("Product tried", value=last_product)
        looked_right = st.segmented_control("Did the grade look right?", ["Yes", "Partly", "No"])
        stuck = st.text_input("Where did they get stuck?")
        would_use = st.segmented_control("Would they use it at the shelf?",
                                         ["Yes", "Maybe", "No"])
        change = st.text_input("What would they change first?")
        if st.form_submit_button("Save feedback", icon=":material/send:", type="primary"):
            save_feedback({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "team": team,
                           "product": product,
                           "grade_shown": last_shown if product == last_product else "",
                           "looked_right": looked_right or "", "stuck": stuck,
                           "would_use": would_use or "", "change_first": change})
            st.toast("Feedback saved", icon=":material/check_circle:")
    if FEEDBACK.exists():
        saved = pd.read_csv(FEEDBACK)
        st.caption(f"{len(saved)} saved in `feedback/expo_feedback.csv`, ready for the LOG table.")
        st.dataframe(saved, hide_index=True, alt="Saved visitor feedback")

with st.expander("Tried at the stand", icon=":material/history:"):
    hist = pd.DataFrame(st.session_state.get("history", []))
    if hist.empty:
        st.caption("Nothing yet: scan a barcode or type a product name.")
    else:
        st.dataframe(hist, hide_index=True, alt="Products tried in this session")
        st.download_button("Download as CSV", hist.to_csv(index=False), "tried_at_stand.csv",
                           mime="text/csv", icon=":material/download:")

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
