from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import RANDOM_STATE, build_preprocessor

def make_pipe(clf, use_fe=True):
    return Pipeline([("prep", build_preprocessor(use_fe)), ("clf", clf)])

BASE = "Logistic Regression (BASELINE)"
DUMMY = "Dummy (mayoritas)"
MODELS = {
    DUMMY: DummyClassifier(strategy="most_frequent"),
    BASE: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "LogReg + class_weight": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, class_weight="balanced", random_state=RANDOM_STATE),
    "KNN (k=25)": KNeighborsClassifier(n_neighbors=25, n_jobs=-1),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=20,
                                            class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE),
    "HistGradientBoosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=5,
                                                           class_weight="balanced", random_state=RANDOM_STATE),
}
