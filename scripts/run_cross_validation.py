from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

from src.config import FIGURES_DIR, METRICS_DIR
from src.data_utils import load_covtype_data
from src.model_utils import get_models

MODEL_NAMES = [
    "decision_tree",
    "bagging",
    "random_forest",
    "adaboost",
    "gradient_boosting",
]
CV_FOLDS = 5


def run_cross_validation(models, X, y):
    results = []

    for model_name, model in models.items():
        print(f"\nRunning {model_name} cross-validation...")

        accuracy_scores = cross_val_score(
            model,
            X,
            y,
            cv=CV_FOLDS,
            scoring="accuracy",
        )
        # Macro F1 matters here because the cover types are very imbalanced.
        f1_scores = cross_val_score(
            model,
            X,
            y,
            cv=CV_FOLDS,
            scoring="f1_macro",
        )

        results.append(
            {
                "model": model_name,
                "accuracy_mean": accuracy_scores.mean(),
                "accuracy_std": accuracy_scores.std(),
                "f1_macro_mean": f1_scores.mean(),
                "f1_macro_std": f1_scores.std(),
            }
        )

    return pd.DataFrame(results)


def make_cross_validation_ready(models):
    cv_models = {}

    for model_name, model in models.items():
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)

        cv_models[model_name] = model

    return cv_models


def save_cross_validation_plot(results_df, output_path):
    model_names = results_df["model"]
    x = np.arange(len(model_names))
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        x - bar_width / 2,
        results_df["accuracy_mean"],
        bar_width,
        yerr=results_df["accuracy_std"],
        capsize=4,
        label="Accuracy",
        color="steelblue",
    )
    ax.bar(
        x + bar_width / 2,
        results_df["f1_macro_mean"],
        bar_width,
        yerr=results_df["f1_macro_std"],
        capsize=4,
        label="Macro F1",
        color="seagreen",
    )

    ax.set_title("5-Fold Cross-Validation Performance")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    print("Loading dataset...")
    X, y = load_covtype_data()

    print("Loading models...")
    models = get_models()
    models = {
        model_name: model
        for model_name, model in models.items()
        if model_name in MODEL_NAMES
    }
    models = make_cross_validation_ready(models)

    results_df = run_cross_validation(models, X, y)

    output_dir = METRICS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    figure_dir = FIGURES_DIR
    figure_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "cross_validation_results.csv"
    figure_path = figure_dir / "cross_validation_comparison.png"

    results_df.to_csv(output_path, index=False)
    save_cross_validation_plot(results_df, figure_path)

    summary_df = results_df.copy()
    summary_df["accuracy_mean"] = summary_df["accuracy_mean"].map("{:.4f}".format)
    summary_df["accuracy_std"] = summary_df["accuracy_std"].map("{:.4f}".format)
    summary_df["f1_macro_mean"] = summary_df["f1_macro_mean"].map("{:.4f}".format)
    summary_df["f1_macro_std"] = summary_df["f1_macro_std"].map("{:.4f}".format)

    print("\nCross-Validation Summary:")
    print(summary_df.to_string(index=False))

    print(f"\nSaved results to {output_path}")
    print(f"Saved figure to {figure_path}")


if __name__ == "__main__":
    main()
