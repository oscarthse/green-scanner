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
        return np.array([self.mode[c] if c else self.fallback for c in cats])
