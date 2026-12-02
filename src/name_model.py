"""Predict from the product name when a product has no category.

87% of unscored Spanish products have no category tag, but 97% have a name
("Lomo ibérico adobado", "Piña troceada"). Two ways to use it:
  NameToGrade     name → grade directly
  NameToCategory  name → most specific known category → category rule's grade

Calibration (model v2): the SGD one-vs-rest scores are turned into probabilities
with a softmax at a temperature T fitted on out-of-fold predictions of the
training set, so "80% confident" means right about 80% of the time. Models
saved before v2 have no temperature and keep their original probabilities.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline


def name_text(df: pd.DataFrame) -> pd.Series:
    return (df["product_name"].fillna("") + " " + df["brands"].fillna("")).str.lower()


def text_classifier(max_features: int | None = None, words: bool = False, alpha: float = 1e-5):
    # char n-grams cope with mixed languages, typos and word forms (cerdo/cerdos);
    # max_features caps the vocabulary on the full export so the model fits a phone.
    # words=True (model v2): char 1-5 n-grams PLUS whole words and word pairs ("leche entera"),
    # +1.6 points exact on the v2 test (scripts/benchmark_models.py)
    sgd = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=50, random_state=42)
    if words:
        return make_pipeline(FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2, sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")),
        ]), sgd)
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                        max_features=max_features),
        sgd,
    )


def softmax_t(scores: np.ndarray, temperature: float) -> np.ndarray:
    z = scores / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(scores: np.ndarray, y: np.ndarray, classes: np.ndarray) -> float:
    """Temperature minimising the log loss of softmax(scores / T) on held-out scores."""
    idx = np.searchsorted(classes, y)

    def nll(t):
        p = softmax_t(scores, t)[np.arange(len(y)), idx]
        return -np.log(np.clip(p, 1e-12, None)).mean()

    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


class NameToGrade:
    def __init__(self, max_features: int | None = None, words: bool = False, alpha: float = 1e-5):
        self.max_features, self.words, self.alpha = max_features, words, alpha

    def config(self) -> dict:
        """Same settings for the out-of-fold copies (models saved before v2 have v1 defaults)."""
        return {"max_features": getattr(self, "max_features", None), "words": getattr(self, "words", False),
                "alpha": getattr(self, "alpha", 1e-5)}

    def fit(self, df: pd.DataFrame) -> "NameToGrade":
        self.clf = text_classifier(**self.config()).fit(name_text(df), df["grade"])
        self.classes_ = self.clf.classes_
        return self

    def calibrate(self, oof_scores: np.ndarray, y: np.ndarray) -> "NameToGrade":
        self.temperature = fit_temperature(oof_scores, np.asarray(y), self.classes_)
        return self

    def decision_function(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.decision_function(name_text(df))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        t = getattr(self, "temperature", None)
        if t:
            return softmax_t(self.decision_function(df), t)
        return self.clf.predict_proba(name_text(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict(name_text(df))


class NameToCategory:
    """Learns the category the rule would use, then reads the grade off the rule."""

    def __init__(self, rule, max_features: int | None = None):
        self.rule = rule
        self.max_features = max_features

    def fit(self, df: pd.DataFrame) -> "NameToCategory":
        target = df["categories_tags"].map(self.rule.category)
        keep = target.notna()
        self.clf = text_classifier(getattr(self, "max_features", None)).fit(
            name_text(df[keep]), target[keep])
        return self

    def predict_category(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict(name_text(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.rule.mode[c] for c in self.predict_category(df)])
