"""Eksperimen M3: konfigurasi fitur A-D dengan 5-fold CV yang sama seperti M2."""
import os

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from src.evaluation import SCORING, folds
from src.feature_selection import K_UTAMA, make_selection_pipe
from src.models import MODELS, make_pipe

OUT = os.path.join("results", "m3")
CACHE = os.path.join(OUT, "cv_per_fold.csv")
KANDIDAT = ["HistGradientBoosting", "Random Forest", "Logistic Regression (BASELINE)"]
# nama: (pakai fitur turunan, pakai seleksi)
KONFIG = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


def jalankan(model, konfig, X, y, k=K_UTAMA):
    """Skor per fold; hasil disimpan di CACHE (hapus berkasnya untuk menghitung ulang)."""
    use_fe, seleksi = KONFIG[konfig]
    k_pakai = k if seleksi else 0
    lama = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame()
    if len(lama):
        ada = lama[(lama.model == model) & (lama.konfig == konfig) & (lama.k == k_pakai)]
        if len(ada):
            return ada
    clf = clone(MODELS[model])
    pipe = make_selection_pipe(clf, use_fe, k) if seleksi else make_pipe(clf, use_fe)
    cv = cross_validate(pipe, X, y, cv=folds(), scoring=SCORING,
                        return_estimator=True, error_score="raise")
    n = len(cv["estimator"][0][:-1].get_feature_names_out())
    baru = pd.DataFrame({"model": model, "konfig": konfig, "k": k_pakai, "fold": range(1, 6),
                         "n_fitur": n, "waktu_latih_dtk": cv["fit_time"],
                         **{m: cv[f"test_{m}"] for m in SCORING}})
    os.makedirs(OUT, exist_ok=True)
    pd.concat([lama, baru]).to_csv(CACHE, index=False)
    return baru
