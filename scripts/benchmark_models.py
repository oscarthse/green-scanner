"""Compare name-model candidates on the exact v2 split (name only, category hidden).

  python scripts/benchmark_models.py      → prints a table, writes reports/v2/benchmark.csv

Every candidate is trained on the same training names (multilingual, as in v2) and
scored on the same 17,911 unseen test products by their primary name. Nothing in the
app changes; the winner is adopted only if it is clearly better and still fits a browser.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from name_model import name_text  # noqa: E402
from train import clean, name_rows, scores  # noqa: E402


def char(maxf=None, ng=(2, 5)):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=ng, min_df=2, sublinear_tf=True, max_features=maxf)


def word():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b")


def sgd(alpha):
    return SGDClassifier(loss="log_loss", alpha=alpha, max_iter=50, random_state=42)


CANDIDATES = {
    # name: (vectorisers, classifier factory)
    "v2 now: char 2-5 (60k) + SGD a=1e-5": ([lambda: char(60000)], lambda: sgd(1e-5)),
    "char 2-5 (all) + SGD a=1e-5": ([lambda: char()], lambda: sgd(1e-5)),
    "char 2-5 (all) + SGD a=3e-6": ([lambda: char()], lambda: sgd(3e-6)),
    "char 1-5 + words 1-2 + SGD a=3e-6": ([lambda: char(ng=(1, 5)), word], lambda: sgd(3e-6)),
    "char 2-5 + words 1-2 + LinearSVC C=0.5": ([lambda: char(), word], lambda: LinearSVC(C=0.5)),
    "char 2-5 + words 1-2 + LogReg C=20": ([lambda: char(), word],
                                           lambda: LogisticRegression(C=20, max_iter=300, solver="saga")),
}


def main() -> None:
    df = clean(pd.read_parquet(ROOT / "data" / "off_es_full.parquet"))
    lab = df[df["grade"].notna()]
    lab = lab[lab["product_name"].fillna("").str.len().gt(0)]
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(lab, groups=name_text(lab)))
    train, test = lab.iloc[tr], lab.iloc[te]
    rows = name_rows(train, True)
    x_tr, y_tr, x_te = name_text(rows), rows["grade"], name_text(test)
    only = sys.argv[1:]  # optional: run a subset by number, e.g. 0 3
    out = []
    for i, (name, (vecs, clf)) in enumerate(CANDIDATES.items()):
        if only and str(i) not in only:
            continue
        t = time.time()
        fitted = [v().fit(x_tr) for v in vecs]
        X_tr = hstack([v.transform(x_tr) for v in fitted]).tocsr()
        X_te = hstack([v.transform(x_te) for v in fitted]).tocsr()
        model = clf().fit(X_tr, y_tr)
        s = scores(test["grade"], model.predict(X_te))
        n_feat = X_tr.shape[1]
        out.append({"model": name, **s, "features": n_feat, "minutes": round((time.time() - t) / 60, 1)})
        print(f"{name:42s} exact {s['accuracy']:.1%}  within one {s['within_one_grade']:.1%}  "
              f"features {n_feat:,}  {out[-1]['minutes']} min", flush=True)
    pd.DataFrame(out).to_csv(ROOT / "reports" / "v2" / "benchmark.csv", index=False)


if __name__ == "__main__":
    main()
