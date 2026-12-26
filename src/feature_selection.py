"""Seleksi fitur dengan Mutual Information (SelectKBest) di dalam pipeline.

Seleksi dipasang setelah preprocessing dan hanya di-fit pada fold latih,
sehingga fold validasi tidak ikut menentukan fitur (tanpa data leakage).
"""
from functools import partial

from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline

from src.data_preprocessing import RANDOM_STATE, build_preprocessor

K_UTAMA = 15


def make_selection_pipe(clf, use_fe, k=K_UTAMA):
    skor = partial(mutual_info_classif, random_state=RANDOM_STATE)
    return Pipeline([("prep", build_preprocessor(use_fe)),
                     ("select", SelectKBest(skor, k=k)),
                     ("clf", clf)])
