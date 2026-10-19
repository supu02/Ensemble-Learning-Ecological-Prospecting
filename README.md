# Ensemble Learning for Forest Cover Type Classification

**Decision Trees · Bagging · Random Forest · AdaBoost · Gradient Boosting · scikit-learn**

This project studies the Forest CoverType classification problem with several ensemble learning methods. The main goal is to compare multiclass performance across different models, and then look more closely at the rare classes with one-vs-rest and class-weighting experiments.

The dataset used here is the Forest CoverType dataset, stored in the project as the canonical file `data/raw/covtype.csv`. The code reads that file directly through the shared loader in `src/data_utils.py`.

## At a glance

- **Dataset:** 581,012 observations, 54 cartographic input features, and 7 forest cover classes.
- **Best held-out multiclass result:** Bagging achieved **96.69% accuracy** and **0.941 macro F1** on the saved 80/20 split.
- **Best saved five-fold CV macro F1:** Random Forest achieved **0.643** (mean across folds).
- **Rare-class focus:** separate one-vs-rest and class-weighting experiments for Aspen and Cottonwood/Willow.

The figures below are recorded results from this repository. The training scripts have not been rerun as part of this documentation update.

## Main multiclass results

The shared split helper uses `test_size=0.2` and `random_state=42`. The main multiclass script calls it **without stratification**. The metrics below are from [the saved results](results/metrics/multiclass_metrics.csv).

| Model | Held-out accuracy | Held-out macro F1 |
|---|---:|---:|
| Decision Tree | 0.9388 | 0.9015 |
| Bagging | **0.9669** | **0.9410** |
| Random Forest | 0.9549 | 0.9249 |
| AdaBoost | 0.5893 | 0.3043 |
| Gradient Boosting | 0.7729 | 0.6850 |

![Bagging confusion matrix](figures/bagging_confusion_matrix.png)

### Cross-validation: a different evaluation protocol

The [cross-validation script](scripts/run_cross_validation.py) calls `cross_val_score(..., cv=5)` separately for accuracy and macro F1. For these classifiers, scikit-learn uses **StratifiedKFold with five folds and no shuffling** by default. This is different from the randomized held-out split above.

| Model | Five-fold mean accuracy | Five-fold mean macro F1 |
|---|---:|---:|
| Decision Tree | 0.5582 | 0.5856 |
| Bagging | 0.5711 | 0.6299 |
| Random Forest | 0.5946 | **0.6433** |
| AdaBoost | **0.6427** | 0.3018 |
| Gradient Boosting | 0.6033 | 0.5219 |

Source: [saved cross-validation results](results/metrics/cross_validation_results.csv).

**Interpretation:** The cross-validation scores are substantially below the held-out scores. Because the split construction differs, the two tables should not be interpreted as interchangeable performance estimates. The saved artifacts do not establish why the discrepancy is so large; possible effects of dataset ordering and split composition need a controlled rerun to investigate. In particular, the held-out Bagging score should not be presented as a validated cross-validation result.

![Saved cross-validation comparison](figures/cross_validation_comparison.png)

## Dataset and evaluation notes

The original dataset is included at `data/raw/covtype.csv`. The shared loader checks the expected feature-column names and uses `Cover_Type` as the target. The rare-class scripts use their own binary one-vs-rest evaluations; their metrics should not be conflated with the seven-class results.

**Reproducibility limits:** The repository contains the scripts, CSV results, figures, and final report, but no preserved trained-model checkpoints or recorded end-to-end execution log for this review. Running the scripts retrains models and can be computationally expensive on the full dataset.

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
