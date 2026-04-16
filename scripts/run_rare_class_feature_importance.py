from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import FIGURES_DIR, RARE_CLASSES, TABLES_DIR
from src.data_utils import load_covtype_data, make_train_test_split
from src.evaluation import get_feature_importances, save_feature_importance_plot
from src.model_utils import get_models

TARGET_CLASS_KEYS = [
    "aspen",
    "cottonwood_willow",
]

FEATURE_IMPORTANCE_MODEL_NAMES = [
    "random_forest",
    "gradient_boosting",
]


def main():
    print("Loading dataset...")
    X, y = load_covtype_data()
    feature_names = list(X.columns)

    print("Loading models...")
    models = get_models()
    models = {
        model_name: model
        for model_name, model in models.items()
        if model_name in FEATURE_IMPORTANCE_MODEL_NAMES
    }

    figure_dir = FIGURES_DIR
    figure_dir.mkdir(parents=True, exist_ok=True)

    output_dir = TABLES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    for target_class_key in TARGET_CLASS_KEYS:
        print(f"\nPreparing {target_class_key} vs Rest labels...")
        target_class = RARE_CLASSES[target_class_key]
        y_binary = (y == target_class).astype(int)

        print("Splitting dataset...")
        X_train, _, y_train, _ = make_train_test_split(
            X,
            y_binary,
            stratify=y_binary,
        )

        for model_name, model in models.items():
            print(f"\nTraining {model_name} for {target_class_key} vs Rest...")

            model.fit(X_train, y_train)
            importances = get_feature_importances(model)

            if importances is None:
                print(f"No feature importances available for {model_name}.")
                continue

            importance_df = pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": importances,
                }
            )
            importance_df = importance_df.sort_values("importance", ascending=False)

            top_15_df = importance_df.head(15)
            output_path = output_dir / f"{target_class_key}_{model_name}_top_15_feature_importances.csv"
            top_15_df.to_csv(output_path, index=False)

            figure_path = figure_dir / f"{target_class_key}_{model_name}_top_15_feature_importance.png"
            save_feature_importance_plot(
                model,
                feature_names,
                output_path=figure_path,
                title=f"{target_class_key} vs Rest {model_name} Top 15 Feature Importance",
                top_n=15,
            )

            print(f"\nTop 10 features for {target_class_key} - {model_name}:")
            print(importance_df.head(10).to_string(index=False))

            print(f"\nSaved feature importances to {output_path}")
            print(f"Saved feature importance plot to {figure_path}")


if __name__ == "__main__":
    main()
