"""Pemuatan, pembersihan, pembagian data, dan preprocessor."""
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "default"
# Daftar kolom (nama mengikuti dokumentasi UCI; PAY_0 diganti PAY_1 agar urutan 1..6 konsisten)
PAY_COLS  = [f"PAY_{i}" for i in range(1, 7)]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
LIST_KATEGORIK = ["SEX", "EDUCATION", "MARRIAGE"]
FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS + BILL_COLS + PAMT_COLS
NEW_FEATS = ["n_late_months", "max_delay", "utilization", "pay_ratio", "avg_bill", "avg_pay_amt"]
UCI_PAGE = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
UCI_ZIP  = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

RENAME_UCIML = {"X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION", "X4": "MARRIAGE", "X5": "AGE",
                "X6": "PAY_1", "X7": "PAY_2", "X8": "PAY_3", "X9": "PAY_4", "X10": "PAY_5", "X11": "PAY_6",
                "X12": "BILL_AMT1", "X13": "BILL_AMT2", "X14": "BILL_AMT3",
                "X15": "BILL_AMT4", "X16": "BILL_AMT5", "X17": "BILL_AMT6",
                "X18": "PAY_AMT1", "X19": "PAY_AMT2", "X20": "PAY_AMT3",
                "X21": "PAY_AMT4", "X22": "PAY_AMT5", "X23": "PAY_AMT6"}


RAW_XLS = os.path.join("data", "raw", "default of credit card clients.xls")

def load_raw(path=RAW_XLS):
    """Pakai berkas di data/raw bila ada; bila tidak, unduh lewat ucimlrepo."""
    if os.path.exists(path):
        d = pd.read_excel(path, header=1)
    else:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=350)
        d = pd.concat([ds.data.features, ds.data.targets.iloc[:, 0].rename(TARGET)], axis=1)
    d = d.rename(columns={"default payment next month": TARGET})
    d = d.rename(columns=RENAME_UCIML).rename(columns={"PAY_0": "PAY_1"})
    raw = d[FEATURES + [TARGET]].astype("int64")
    assert raw.shape == (30000, 24), f"Bentuk data tidak sesuai: {raw.shape}"
    return raw

def clean(raw):
    df = raw.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df.drop_duplicates().reset_index(drop=True)

def split(df):
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=RANDOM_STATE)
    assert set(train.index).isdisjoint(test.index)
    assert pd.concat([train, test]).duplicated().sum() == 0
    return train, test

def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))

def build_preprocessor(use_fe=True):
    log_cols  = ["LIMIT_BAL"] + BILL_COLS + PAMT_COLS
    plain_num = ["AGE"] + PAY_COLS
    if use_fe:
        log_cols  = log_cols + ["utilization", "pay_ratio", "avg_bill", "avg_pay_amt"]
        plain_num = plain_num + ["n_late_months", "max_delay"]
    return ColumnTransformer([
        ("log_num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
                              ("sc", StandardScaler())]), log_cols),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), plain_num),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), LIST_KATEGORIK),
    ])
