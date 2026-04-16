# Ensemble Learning Project

This project studies the Forest CoverType classification problem with several ensemble learning methods. The main goal is to compare multiclass performance across different models, and then look more closely at the rare classes with one-vs-rest and class-weighting experiments.

The dataset used here is the Forest CoverType dataset, stored in the project as the canonical file `data/raw/covtype.csv`. The code reads that file directly through the shared loader in `src/data_utils.py`.

## Project structure

- `data/raw/covtype.csv`: canonical dataset file used by the scripts and notebook
- `notebooks/01_data_exploration.ipynb`: short exploratory notebook
- `src/`: shared code for data loading, model setup, evaluation, and config
- `scripts/`: scripts for the main experiments
- `figures/`: generated plots
- `results/metrics/`: generated metrics tables in CSV format
- `results/tables/`: generated feature-importance tables in CSV format
- `reports/supriya_malla_ensemble_learning_project.pdf`: final report PDF
- `reports/final_report.md`: source markdown for the report

## Environment setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If the environment is already created, just activate it and run the scripts below.

## Main experiment scripts

### 1. Multiclass experiment

Runs all main models on the full multiclass task.

```bash
./.venv/bin/python scripts/run_multiclass.py
```

Outputs:
- `results/metrics/multiclass_metrics.csv`
- confusion matrices in `figures/` such as `decision_tree_confusion_matrix.png`
- multiclass feature importance plots in `figures/` for the tree-based models

### 2. One-vs-rest rare-class experiments

Runs the binary rare-class task for one selected class.

Aspen vs Rest:

```bash
./.venv/bin/python scripts/run_ovr.py --target-class aspen
```

Cottonwood/Willow vs Rest:

```bash
./.venv/bin/python scripts/run_ovr.py --target-class cottonwood_willow
```

Outputs:
- `results/metrics/ovr_aspen_metrics.csv`
- `results/metrics/ovr_cottonwood_willow_metrics.csv`
- `figures/ovr_aspen_roc_curve.png`
- `figures/ovr_cottonwood_willow_roc_curve.png`

### 3. Class-weighting rare-class experiments

Compares normal and class-weighted models for a selected rare class.

Aspen vs Rest:

```bash
./.venv/bin/python scripts/run_class_weighting.py --target-class aspen
```

Cottonwood/Willow vs Rest:

```bash
./.venv/bin/python scripts/run_class_weighting.py --target-class cottonwood_willow
```

Outputs:
- `results/metrics/class_weighting_aspen_metrics.csv`
- `results/metrics/class_weighting_cottonwood_willow_metrics.csv`

### 4. Feature importance

This script runs feature importance for the main multiclass tree-based models.

```bash
./.venv/bin/python scripts/run_feature_importance.py
```

Outputs:
- tables in `results/tables/`
- plots in `figures/`

There is also a separate script for the rare-class feature importance analysis:

```bash
./.venv/bin/python scripts/run_rare_class_feature_importance.py
```

### 5. Cross-validation

Runs 5-fold cross-validation for the selected multiclass models.

```bash
./.venv/bin/python scripts/run_cross_validation.py
```

Outputs:
- `results/metrics/cross_validation_results.csv`
- `figures/cross_validation_comparison.png`

### 6. Learning curves

Runs learning-curve experiments for the selected multiclass models.

```bash
./.venv/bin/python scripts/run_learning_curves.py
```

Outputs:
- `results/metrics/learning_curve_results.csv`
- `figures/learning_curve_accuracy.png`
- `figures/learning_curve_macro_f1.png`

## Where the final outputs are

- Final figures: `figures/`
- Final metrics CSVs: `results/metrics/`
- Final tables: `results/tables/`

## Final report

The final report file for submission is:

`reports/supriya_malla_ensemble_learning_project.pdf`

The editable markdown version is:

`reports/final_report.md`
