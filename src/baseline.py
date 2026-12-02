"""Rule baseline: the grade a simple lookup gets without any AI."""
from collections import Counter

import numpy as np
import pandas as pd

from features import as_list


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

    def category(self, cats) -> str | None:
        """The most specific category tag with enough training examples."""
        known = [c for c in as_list(cats) if c in self.mode]
        return min(known, key=self.size.get) if known else None

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        cats = df["categories_tags"].map(self.category)
        # pandas turns a missing category into NaN, which is truthy: test for a real string
        return np.array([self.mode[c] if isinstance(c, str) else self.fallback for c in cats])


# Keyword lists for the honest "three-condition rule" when a product has no
# category. Spanish, Catalan and English stems, matched on the lower-cased name.
HIGH_IMPACT = ("ternera", "vacuno", "buey", "beef", "cordero", "lamb", "chuleta", "hamburguesa",
               "burger", "jamon", "jamón", "chorizo", "salchich", "embutido", "lomo", "cerdo",
               "queso", "cheese", "formatge", "mantequilla", "butter", "chocolate", "cafe",
               "café", "coffee", "gambas", "langostino", "atun", "atún")
LOW_IMPACT = ("fruta", "fruit", "manzana", "platano", "plátano", "naranja", "verdura",
              "vegetal", "lechuga", "tomate", "zanahoria", "patata", "legumbre", "lenteja",
              "garbanzo", "alubia", "judia", "judía", "arroz", "rice", "pasta", "harina",
              "avena", "oat", "pan ", "bread", "agua", "water")


class NameKeywordRule:
    """No-AI baseline for products without a category.

    Three conditions: a high-impact word → E, a low-impact word → A or B (the
    most common of the two in training), otherwise the majority grade.
    """

    def fit(self, df: pd.DataFrame) -> "NameKeywordRule":
        self.fallback = df["grade"].mode()[0]
        low = df["grade"].where(df["grade"].isin(["A", "B"])).dropna()
        self.low_grade = low.mode()[0] if len(low) else "B"
        return self

    def predict_one(self, name: str) -> str:
        name = f" {name.lower()} "
        if any(w in name for w in HIGH_IMPACT):
            return "E"
        if any(w in name for w in LOW_IMPACT):
            return self.low_grade
        return self.fallback

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_one(n) for n in df["product_name"].fillna("")])
