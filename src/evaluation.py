import time
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_preprocessing import RANDOM_STATE
from src.models import make_pipe

SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
           "roc_auc": "roc_auc", "pr_auc": "average_precision"}

def folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def cv_models(models, X, y):
    """Validasi silang 5-fold pada data latih. Mengembalikan tabel ringkas dan skor per fold."""
    rows, per_fold = [], {}
    for name, clf in models.items():
        t0 = time.time()
        cv = cross_validate(make_pipe(clf), X, y, cv=folds(), scoring=SCORING, error_score="raise")
        per_fold[name] = cv
        row = {"Model": name}
        for m in SCORING:
            row[m], row[m + "_std"] = cv[f"test_{m}"].mean(), cv[f"test_{m}"].std()
        row["waktu_dtk"] = round(time.time() - t0, 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model"), per_fold
