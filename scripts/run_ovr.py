import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# This lets the script run directly without installing the project as a package.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import load_covtype_data, make_train_test_split
from src.model_utils import get_models
from src.evaluation import (
    evaluate_binary,
    convert_results_to_dataframe,
    get_prediction_scores,
    save_roc_curve_plot,
)
from src.config import FIGURES_DIR, METRICS_DIR, RARE_CLASSES


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one-vs-rest rare-class experiments for a selected class.",
    )
    parser.add_argument(
        "--target-class",
        required=True,
        choices=sorted(RARE_CLASSES.keys()),
        help="Rare class key to evaluate against the rest.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    target_class_key = args.target_class

    print("Loading dataset...")
    X, y = load_covtype_data()

    print(f"Preparing {target_class_key} vs Rest labels...")
    target_class = RARE_CLASSES[target_class_key]
    y_binary = (y == target_class).astype(int)

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y_binary,
        stratify=y_binary,
    )

    print("Loading models...")
    models = get_models()

    all_results = {}
    roc_results = {}
    figure_dir = FIGURES_DIR
    figure_dir.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_score = get_prediction_scores(model, X_test)

        results = evaluate_binary(y_test, y_pred, y_score=y_score)
        all_results[model_name] = results

        if y_score is not None:
            roc_results[model_name] = {
                "y_true": y_test,
                "y_score": y_score,
                "auc": results["auc"],
            }

    results_df = convert_results_to_dataframe(all_results)

    # Keep the target class in the filename so the two rare-class runs stay separate.
    figure_path = figure_dir / f"ovr_{target_class_key}_roc_curve.png"
    save_roc_curve_plot(
        roc_results,
        output_path=figure_path,
        title=f"{target_class_key} vs Rest ROC Curve",
    )

    output_dir = METRICS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"ovr_{target_class_key}_metrics.csv"
    results_df.to_csv(output_path, index=False)

    print("\nFinal Results:")
    print(results_df)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
