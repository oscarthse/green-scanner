"""Turn raw OFF rows into model features.

Structured features (origin bucket, packaging material, diet/palm flags,
organic) follow the plan in "4 - Final idea". Tags are kept as tokens so the
model can use category, packaging and label tags directly.
"""
import numpy as np
import pandas as pd

GRADES = ["A", "B", "C", "D", "E"]

EU = {
    "austria", "belgium", "bulgaria", "croatia", "cyprus", "czech-republic", "denmark",
    "estonia", "finland", "france", "germany", "greece", "hungary", "ireland", "italy",
    "latvia", "lithuania", "luxembourg", "malta", "netherlands", "poland", "portugal",
    "romania", "slovakia", "slovenia", "sweden", "european-union",
}
SPAIN = {"spain", "andalusia", "catalonia", "galicia", "valencian-community", "basque-country",
         "castile-and-leon", "castilla-la-mancha", "aragon", "murcia", "navarre", "asturias",
         "canary-islands", "balearic-islands", "extremadura", "la-rioja", "cantabria", "madrid"}

MATERIALS = {
    "plastic": ("plastic", "pet", "pp", "polypropylene", "polyethylene", "hdpe", "ldpe", "ps"),
    "glass": ("glass",),
    "paper": ("paper", "cardboard", "carton", "tetra"),
    "metal": ("metal", "aluminium", "aluminum", "steel", "tin", "can"),
}


def as_list(x) -> list[str]:
    return list(x) if x is not None and not (isinstance(x, float) and np.isnan(x)) else []


def strip_lang(tag: str) -> str:
    return tag.split(":", 1)[-1]


def to_grade(raw) -> str | None:
    """Green-Score grades a-plus..f mapped onto the A–E scale of our plan."""
    if not isinstance(raw, str):
        return None
    raw = raw.lower()
    if raw == "a-plus":
        return "A"
    if raw == "f":
        return "E"
    return raw.upper() if raw.upper() in GRADES else None


def origin_bucket(tags) -> str:
    places = {strip_lang(t) for t in as_list(tags)}
    if not places:
        return "unknown"
    if places & SPAIN:
        return "local"
    if places <= EU:
        return "eu"
    if "non-european-union" in places or places - EU:
        return "non_eu"
    return "unknown"


def packaging_material(tags) -> str:
    words = " ".join(strip_lang(t) for t in as_list(tags)).replace("-", " ").split()
    for material, keys in MATERIALS.items():
        if any(w in keys for w in words):
            return material
    return "unknown"


def structured(df: pd.DataFrame) -> pd.DataFrame:
    analysis = df["ingredients_analysis_tags"].map(lambda t: set(as_list(t)))
    labels = df["labels_tags"].map(lambda t: set(as_list(t)))
    return pd.DataFrame({
        "origin": df["origins_tags"].map(origin_bucket),
        "packaging": df["packaging_tags"].map(packaging_material),
        "vegan": analysis.map(lambda s: "en:vegan" in s).astype(int),
        "non_vegetarian": analysis.map(lambda s: "en:non-vegetarian" in s).astype(int),
        "palm_oil": analysis.map(lambda s: "en:palm-oil" in s).astype(int),
        "organic": labels.map(lambda s: bool(s & {"en:organic", "en:eu-organic"})).astype(int),
        "n_ingredients": df["ingredients_n"].fillna(-1),
    }, index=df.index)


def tokens(df: pd.DataFrame) -> pd.Series:
    """Bag of tags per product: categories, food groups, packaging shapes, labels."""
    cols = ["categories_tags", "food_groups_tags", "packaging_shapes_tags", "labels_tags"]
    return df[cols].apply(
        lambda r: [f"{c.split('_')[0]}={t}" for c in cols for t in as_list(r[c])], axis=1
    )


class Featurizer:
    """Fits a tag vocabulary on training rows; turns any rows into a numeric matrix."""

    def __init__(self, min_count: int = 20, max_tokens: int = 800):
        self.min_count = min_count
        self.max_tokens = max_tokens

    def fit(self, df: pd.DataFrame) -> "Featurizer":
        counts = tokens(df).explode().value_counts()
        keep = counts[counts >= self.min_count].head(self.max_tokens)
        self.vocab = {t: i for i, t in enumerate(keep.index)}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        s = pd.get_dummies(structured(df), columns=["origin", "packaging"], dtype=int)
        for col in [f"origin_{v}" for v in ("local", "eu", "non_eu", "unknown")] + [
            f"packaging_{v}" for v in (*MATERIALS, "unknown")
        ]:
            if col not in s:
                s[col] = 0
        bag = np.zeros((len(df), len(self.vocab)), dtype=np.int8)
        for row, toks in enumerate(tokens(df)):
            for t in toks:
                j = self.vocab.get(t)
                if j is not None:
                    bag[row, j] = 1
        bag = pd.DataFrame(bag, columns=list(self.vocab), index=df.index)
        return pd.concat([s.sort_index(axis=1), bag], axis=1)
