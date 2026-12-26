"""Eksperimen M4: representasi baru (fitur tren) dan model baru (MLP)."""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data_preprocessing import (BILL_COLS, PAY_COLS, RANDOM_STATE, build_preprocessor,
                                    signed_log)
from src.evaluation import SCORING, folds
from src.models import BASE, MODELS

TREND = ["bill_trend", "pay_trend", "delay_trend", "recent_pay_ratio", "bill_volatility"]


def add_trend(d):
    """Fitur tren, dihitung per baris tanpa target (tidak ada data leakage)."""
    d = d.copy()
    lim = d["LIMIT_BAL"]
    d["bill_trend"] = (d["BILL_AMT1"] - d["BILL_AMT6"]) / lim
    d["pay_trend"] = (d[["PAY_AMT1", "PAY_AMT2", "PAY_AMT3"]].mean(axis=1)
                      - d[["PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]].mean(axis=1)) / lim
    d["delay_trend"] = d[PAY_COLS[:3]].mean(axis=1) - d[PAY_COLS[3:]].mean(axis=1)
    d["recent_pay_ratio"] = d["PAY_AMT1"] / (d["BILL_AMT2"].clip(lower=0) + 1)
    d["bill_volatility"] = d[BILL_COLS].std(axis=1) / lim
    return d


def pipa(clf, tren):
    prep = build_preprocessor(True)
    if tren:
        blok = Pipeline([("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
                         ("sc", StandardScaler())])
        prep = ColumnTransformer(prep.transformers + [("tren", blok, TREND)])
    return Pipeline([("prep", prep), ("clf", clf)])


def daftar_eksperimen():
    hgb = MODELS["HistGradientBoosting"]
    tuned = clone(hgb).set_params(**json.load(open("results/tables/best_params.json"))["HistGradientBoosting"])
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True,
                        max_iter=300, random_state=RANDOM_STATE)
    return {"A: HGB (M2/M3)": (hgb, False), "T: HGB tuned": (tuned, False),
            "B: HGB + fitur tren": (hgb, True), "C: MLP": (mlp, False),
            "D: MLP + fitur tren": (mlp, True), "LogReg baseline": (MODELS[BASE], False)}


def jalankan(X, y):
    X = add_trend(X)
    ringkas, per_fold = [], {}
    for nama, (clf, tren) in daftar_eksperimen().items():
        cv = cross_validate(pipa(clone(clf), tren), X, y, cv=folds(), scoring=SCORING)
        per_fold[nama] = cv["test_pr_auc"]
        baris = {"eksperimen": nama, **{m: cv[f"test_{m}"].mean() for m in SCORING},
                 "pr_auc_std": cv["test_pr_auc"].std(), "waktu_latih_dtk": cv["fit_time"].sum()}
        ringkas.append(baris)
    return pd.DataFrame(ringkas).set_index("eksperimen"), pd.DataFrame(per_fold)
