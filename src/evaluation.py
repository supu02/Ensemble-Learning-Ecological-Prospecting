import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def evaluate_multiclass(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "f1_weighted": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
    }


def evaluate_binary(y_true, y_pred, y_score=None):
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
    }

    if y_score is not None:
        results["auc"] = roc_auc_score(y_true, y_score)

    return results


def get_prediction_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    if hasattr(model, "decision_function"):
        return model.decision_function(X)

    return None


def save_confusion_matrix_plot(y_true, y_pred, labels, display_labels, output_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    wrapped_labels = [
        label.replace("/", "/\n").replace(" ", "\n")
        for label in display_labels
    ]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=wrapped_labels)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=0, colorbar=False, values_format="d")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.tick_params(axis="both", labelsize=9)

    if disp.text_ is not None:
        for text in disp.text_.ravel():
            text.set_fontsize(8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def get_classification_report_dataframe(y_true, y_pred, labels, target_names):
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    return pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})


def get_feature_importances(model):
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_

    if hasattr(model, "estimators_"):
        importances = []

        for estimator in model.estimators_:
            if hasattr(estimator, "feature_importances_"):
                importances.append(estimator.feature_importances_)

        if importances:
            return np.mean(importances, axis=0)

    return None


def save_feature_importance_plot(model, feature_names, output_path, title, top_n=15):
    importances = get_feature_importances(model)

    if importances is None:
        return

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    )

    importance_df = importance_df.sort_values("importance", ascending=False).head(top_n)
    importance_df = importance_df.sort_values("importance")
    importance_df["feature"] = importance_df["feature"].str.replace("_", " ", regex=False)

    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.barh(importance_df["feature"], importance_df["importance"], color="seagreen")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Importance")
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_roc_curve_plot(roc_results, output_path, title):
    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, values in roc_results.items():
        fpr, tpr, _ = roc_curve(values["y_true"], values["y_score"])
        ax.plot(fpr, tpr, label=f"{model_name} (AUC={values['auc']:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def convert_results_to_dataframe(results_dict):
    results_df = pd.DataFrame(results_dict).T
    results_df = results_df.reset_index()
    results_df = results_df.rename(columns={"index": "model"})

    return results_df
