from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR, METRICS_DIR
from src.data_utils import load_covtype_data, make_train_test_split
from src.model_utils import get_models
from src.evaluation import evaluate_multiclass

TRAIN_FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
MODEL_NAMES = [
    "decision_tree",
    "bagging",
    "random_forest",
    "gradient_boosting",
]


def make_learning_curve_ready(models):
    prepared_models = {}

    for model_name, model in models.items():
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)

        prepared_models[model_name] = model

    return prepared_models


def get_training_subset(X_train, y_train, train_fraction):
    if train_fraction == 1.0:
        return X_train, y_train

    subset_df = X_train.copy()
    subset_df["Cover_Type"] = y_train.values
    subset_df = subset_df.sample(frac=train_fraction, random_state=42)

    X_subset = subset_df.drop(columns=["Cover_Type"])
    y_subset = subset_df["Cover_Type"]

    return X_subset, y_subset


def save_learning_curve_plot(results_df, metric_name, output_path, title):
    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name in MODEL_NAMES:
        model_results = results_df[results_df["model"] == model_name]
        ax.plot(
            model_results["train_fraction"],
            model_results[metric_name],
            marker="o",
            label=model_name,
        )

    ax.set_title(title)
    ax.set_xlabel("Training Fraction")
    ax.set_ylabel(metric_name.replace("_", " ").title())
    ax.set_xticks(TRAIN_FRACTIONS)
    ax.set_ylim(0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    print("Loading dataset...")
    X, y = load_covtype_data()

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)

    print("Loading models...")
    models = get_models()
    models = {
        model_name: model
        for model_name, model in models.items()
        if model_name in MODEL_NAMES
    }
    models = make_learning_curve_ready(models)

    all_results = []

    for model_name, model in models.items():
        print(f"\nRunning learning curve for {model_name}...")

        for train_fraction in TRAIN_FRACTIONS:
            X_subset, y_subset = get_training_subset(X_train, y_train, train_fraction)

            print(f"Training with {int(train_fraction * 100)}% of training data...")

            model.fit(X_subset, y_subset)
            y_pred = model.predict(X_test)

            results = evaluate_multiclass(y_test, y_pred)
            all_results.append(
                {
                    "model": model_name,
                    "train_fraction": train_fraction,
                    "n_train_samples": len(X_subset),
                    "accuracy": results["accuracy"],
                    "macro_f1": results["f1_macro"],
                }
            )

    results_df = pd.DataFrame(all_results)

    output_dir = METRICS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    figure_dir = FIGURES_DIR
    figure_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "learning_curve_results.csv"
    accuracy_figure_path = figure_dir / "learning_curve_accuracy.png"
    f1_figure_path = figure_dir / "learning_curve_macro_f1.png"

    results_df.to_csv(output_path, index=False)

    save_learning_curve_plot(
        results_df,
        metric_name="accuracy",
        output_path=accuracy_figure_path,
        title="Learning Curves - Accuracy",
    )
    save_learning_curve_plot(
        results_df,
        metric_name="macro_f1",
        output_path=f1_figure_path,
        title="Learning Curves - Macro F1",
    )

    summary_df = results_df.copy()
    summary_df["train_fraction"] = summary_df["train_fraction"].map("{:.2f}".format)
    summary_df["accuracy"] = summary_df["accuracy"].map("{:.4f}".format)
    summary_df["macro_f1"] = summary_df["macro_f1"].map("{:.4f}".format)

    print("\nLearning Curve Summary:")
    print(summary_df.to_string(index=False))

    print(f"\nSaved results to {output_path}")
    print(f"Saved figure to {accuracy_figure_path}")
    print(f"Saved figure to {f1_figure_path}")


if __name__ == "__main__":
    main()
