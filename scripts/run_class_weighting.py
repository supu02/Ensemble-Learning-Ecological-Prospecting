import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# This lets the script run directly without installing the project as a package.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import load_covtype_data, make_train_test_split
from src.model_utils import get_models
from src.evaluation import evaluate_binary, convert_results_to_dataframe
from src.config import METRICS_DIR, RARE_CLASSES

WEIGHTED_MODEL_NAMES = ["decision_tree", "bagging", "random_forest"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run class-weighting rare-class experiments for a selected class.",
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

    all_results = {}

    # Only these models support the class-weight comparison used in this experiment.
    weighted_models = get_models(use_class_weight=True)
    weighted_models = {
        model_name: model
        for model_name, model in weighted_models.items()
        if model_name in WEIGHTED_MODEL_NAMES
    }

    experiments = {
        "normal": get_models(),
        "balanced": weighted_models,
    }

    for setting_name, models in experiments.items():
        print(f"\nRunning {setting_name} models...")

        for model_name, model in models.items():
            result_name = f"{setting_name}_{model_name}"
            print(f"\nTraining {result_name}...")

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            results = evaluate_binary(y_test, y_pred)
            all_results[result_name] = results

    results_df = convert_results_to_dataframe(all_results)

    output_dir = METRICS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep the target class in the filename so Aspen and Cottonwood/Willow do not overwrite each other.
    output_path = output_dir / f"class_weighting_{target_class_key}_metrics.csv"
    results_df.to_csv(output_path, index=False)

    print("\nFinal Results:")
    print(results_df)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
