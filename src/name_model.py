"""Predict from the product name when a product has no category.

87% of unscored Spanish products have no category tag, but 97% have a name
("Lomo ibérico adobado", "Piña troceada"). Two ways to use it:
  NameToGrade     name → grade directly
  NameToCategory  name → most specific known category → category rule's grade
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline


def name_text(df: pd.DataFrame) -> pd.Series:
    return (df["product_name"].fillna("") + " " + df["brands"].fillna("")).str.lower()


def text_classifier():
    # char n-grams cope with mixed languages, typos and word forms (cerdo/cerdos)
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=50, random_state=42),
    )


class NameToGrade:
    def fit(self, df: pd.DataFrame) -> "NameToGrade":
        self.clf = text_classifier().fit(name_text(df), df["grade"])
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(name_text(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict(name_text(df))


class NameToCategory:
    """Learns the category the rule would use, then reads the grade off the rule."""

    def __init__(self, rule):
        self.rule = rule

    def fit(self, df: pd.DataFrame) -> "NameToCategory":
        target = df["categories_tags"].map(self.rule.category)
        keep = target.notna()
        self.clf = text_classifier().fit(name_text(df[keep]), target[keep])
        return self

    def predict_category(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict(name_text(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.rule.mode[c] for c in self.predict_category(df)])
