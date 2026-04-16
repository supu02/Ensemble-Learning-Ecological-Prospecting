from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)

from src.config import RANDOM_STATE


def get_models(use_class_weight=False):
    tree_kwargs = {"random_state": RANDOM_STATE}
    forest_kwargs = {
        "n_estimators": 100,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }

    if use_class_weight:
        tree_kwargs["class_weight"] = "balanced"
        forest_kwargs["class_weight"] = "balanced"

    models = {
        "decision_tree": DecisionTreeClassifier(
            **tree_kwargs
        ),

        "bagging": BaggingClassifier(
            estimator=DecisionTreeClassifier(**tree_kwargs),
            n_estimators=50,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "random_forest": RandomForestClassifier(
            **forest_kwargs
        ),

        "adaboost": AdaBoostClassifier(
            n_estimators=50,
            random_state=RANDOM_STATE,
        ),

        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
    }

    return models
