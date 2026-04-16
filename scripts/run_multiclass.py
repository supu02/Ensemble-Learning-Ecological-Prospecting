from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# This lets the script run directly without installing the project as a package.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import load_covtype_data, make_train_test_split
from src.model_utils import get_models
from src.evaluation import (
    evaluate_multiclass,
    convert_results_to_dataframe,
    save_confusion_matrix_plot,
    save_feature_importance_plot,
)
from src.config import CLASS_NAMES, FIGURES_DIR, METRICS_DIR

FEATURE_IMPORTANCE_MODELS = [
    "decision_tree",
    "bagging",
    "random_forest",
    "gradient_boosting",
]


def main():
    print("Loading dataset...")
    X, y = load_covtype_data()
    feature_names = list(X.columns)

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)

    print("Loading models...")
    models = get_models()

    all_results = {}
    class_labels = list(CLASS_NAMES.keys())
    class_names = list(CLASS_NAMES.values())
    figure_dir = FIGURES_DIR
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Reusing one split keeps the model comparison on the same test set.
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results = evaluate_multiclass(y_test, y_pred)
        all_results[model_name] = results

        figure_path = figure_dir / f"{model_name}_confusion_matrix.png"
        save_confusion_matrix_plot(
            y_test,
            y_pred,
            labels=class_labels,
            display_labels=class_names,
            output_path=figure_path,
            title=f"{model_name} Confusion Matrix",
        )

        if model_name in FEATURE_IMPORTANCE_MODELS:
            importance_path = figure_dir / f"{model_name}_feature_importance.png"
            save_feature_importance_plot(
                model,
                feature_names,
                output_path=importance_path,
                title=f"{model_name} Feature Importance",
            )

    results_df = convert_results_to_dataframe(all_results)

    output_dir = METRICS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "multiclass_metrics.csv"
    results_df.to_csv(output_path, index=False)

    print("\nFinal Results:")
    print(results_df)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
