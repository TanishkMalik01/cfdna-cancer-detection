"""
Comprehensive evaluation and visualization module for cfDNA 5hmC
cancer detection and tissue-of-origin prediction.
"""

from typing import Dict, Any, Optional, List, Union, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)


def compute_binary_metrics(
    y_true: Union[pd.Series, np.ndarray, List[int]],
    y_pred: Union[pd.Series, np.ndarray, List[int]],
    y_prob: Union[pd.Series, np.ndarray, List[float]],
) -> Dict[str, Any]:
    """
    Computes comprehensive binary classification metrics.

    Parameters
    ----------
    y_true : array-like
        True binary labels (0=Healthy, 1=Cancer).
    y_pred : array-like
        Predicted binary labels.
    y_prob : array-like
        Predicted probabilities for positive class (1).

    Returns
    -------
    dict with:
      accuracy, balanced_accuracy, sensitivity, specificity,
      precision, f1, roc_auc, pr_auc, mcc, fpr, tpr
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    # Confusion matrix elements: TN, FP, FN, TP
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        # Fallback if only one class is present in true/pred
        tn = fp = fn = tp = 0
        if len(y_true_arr) > 0 and y_true_arr[0] == 0:
            tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
            fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
        else:
            tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
            fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    mcc = float(matthews_corrcoef(y_true_arr, y_pred_arr))

    # ROC AUC and curve
    try:
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    except Exception:
        roc_auc = 0.5
        fpr = np.array([0.0, 1.0])
        tpr = np.array([0.0, 1.0])

    # PR AUC
    try:
        precision_curve, recall_curve, _ = precision_recall_curve(y_true_arr, y_prob_arr)
        pr_auc = float(auc(recall_curve, precision_curve))
    except Exception:
        pr_auc = 0.0

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": prec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": mcc,
        "fpr": fpr,
        "tpr": tpr,
    }


def compute_multiclass_metrics(
    y_true: Union[pd.Series, np.ndarray, List[Any]],
    y_pred: Union[pd.Series, np.ndarray, List[Any]],
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """
    Computes comprehensive multi-class metrics for tissue-of-origin prediction.

    Parameters
    ----------
    y_true : array-like
        True class labels (strings or integers).
    y_pred : array-like
        Predicted class labels.
    y_prob : np.ndarray
        Predicted class probability matrix of shape (n_samples, n_classes).
    class_names : list of str
        List of class names corresponding to columns of y_prob.

    Returns
    -------
    dict with:
      balanced_accuracy, macro_f1, weighted_f1, mcc,
      top1_accuracy, top3_accuracy, confusion_matrix,
      per_class_metrics, classification_report
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    # Mapping to handle string vs integer labels
    class_name_list = list(class_names)
    n_classes = len(class_name_list)

    # Ensure y_true and y_pred have consistent types (e.g. if one is integer indices and one is class strings)
    if len(class_name_list) > 0 and isinstance(class_name_list[0], str):
        if np.issubdtype(y_pred_arr.dtype, np.integer):
            y_pred_arr = np.array([class_name_list[p] if 0 <= p < len(class_name_list) else str(p) for p in y_pred_arr])
        if np.issubdtype(y_true_arr.dtype, np.integer):
            y_true_arr = np.array([class_name_list[p] if 0 <= p < len(class_name_list) else str(p) for p in y_true_arr])

    # Standard metrics
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    top1_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true_arr, y_pred_arr))

    # Top-3 Accuracy: fraction where true label is in top-3 predicted classes
    top3_correct = 0
    total_samples = len(y_true_arr)

    for i in range(total_samples):
        # Sort class indices descending by probability
        sorted_indices = np.argsort(y_prob_arr[i])[::-1]
        top3_indices = sorted_indices[: min(3, n_classes)]
        top3_classes = [class_name_list[idx] for idx in top3_indices]
        if y_true_arr[i] in top3_classes or (
            isinstance(y_true_arr[i], (int, np.integer)) and y_true_arr[i] in top3_indices
        ):
            top3_correct += 1

    top3_acc = float(top3_correct / total_samples) if total_samples > 0 else 0.0

    # Confusion matrix aligned with class_name_list
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=class_name_list)

    # Per-class precision, recall, f1
    per_class_metrics = {}
    clf_rep_dict = classification_report(
        y_true_arr, y_pred_arr, labels=class_name_list, output_dict=True, zero_division=0
    )
    for c in class_name_list:
        if c in clf_rep_dict:
            per_class_metrics[c] = {
                "precision": float(clf_rep_dict[c]["precision"]),
                "recall": float(clf_rep_dict[c]["recall"]),
                "f1": float(clf_rep_dict[c]["f1-score"]),
                "support": int(clf_rep_dict[c]["support"]),
            }

    clf_rep_str = classification_report(
        y_true_arr, y_pred_arr, labels=class_name_list, zero_division=0
    )

    return {
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mcc": mcc,
        "top1_accuracy": top1_acc,
        "top3_accuracy": top3_acc,
        "confusion_matrix": cm,
        "per_class_metrics": per_class_metrics,
        "classification_report": clf_rep_str,
    }


def sensitivity_at_specificity(
    y_true: Union[pd.Series, np.ndarray, List[int]],
    y_prob: Union[pd.Series, np.ndarray, List[float]],
    target_specificity: float = 0.98,
) -> float:
    """
    Computes sensitivity (true positive rate) at a given target specificity.
    Crucial benchmark for early cancer detection screening where high specificity
    (e.g., 98% or 99%) is mandatory to minimize false alarms in healthy populations.

    Parameters
    ----------
    y_true : array-like
        True binary labels (0=Healthy, 1=Cancer).
    y_prob : array-like
        Predicted probabilities for positive class (1).
    target_specificity : float
        Target minimum specificity (e.g., 0.98).

    Returns
    -------
    float
        Sensitivity achieved at the target specificity threshold.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    # Specificity = 1 - FPR
    # We want Specificity >= target_specificity  <=>  FPR <= (1 - target_specificity)
    max_allowable_fpr = 1.0 - target_specificity
    eligible_indices = np.where(fpr <= max_allowable_fpr)[0]

    if len(eligible_indices) == 0:
        return 0.0

    # Max TPR among points where FPR <= max_allowable_fpr
    return float(np.max(tpr[eligible_indices]))


def _setup_plot_style() -> None:
    """Applies a clean, modern dark publication-quality aesthetic."""
    plt.style.use("dark_background")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.edgecolor"] = "#4B5563"
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["grid.color"] = "#374151"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.6


def plot_roc_curves(
    results_dict: Dict[str, Dict[str, Any]],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plots overlaid ROC curves for multiple models with dark background styling.

    Parameters
    ----------
    results_dict : dict
        Dict mapping model_name -> dict containing 'fpr', 'tpr', 'roc_auc'.
    save_path : str or Path, optional
        Filepath to save figure.

    Returns
    -------
    plt.Figure
    """
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)

    palette = ["#38BDF8", "#F43F5E", "#10B981", "#A855F7", "#F59E0B", "#EC4899"]

    for idx, (model_name, res) in enumerate(results_dict.items()):
        color = palette[idx % len(palette)]
        fpr = res.get("fpr", np.array([0, 1]))
        tpr = res.get("tpr", np.array([0, 1]))
        auc_score = res.get("roc_auc", 0.5)

        clean_name = model_name.replace("_", " ").title()
        ax.plot(
            fpr,
            tpr,
            label=f"{clean_name} (AUC = {auc_score:.3f})",
            color=color,
            linewidth=2.2,
        )

    # Chance line
    ax.plot([0, 1], [0, 1], linestyle=":", color="#9CA3AF", linewidth=1.5, label="Random Guess (0.50)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, labelpad=10, color="#E5E7EB")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12, labelpad=10, color="#E5E7EB")
    ax.set_title("Multi-Cancer Detection: Receiver Operating Characteristic (ROC)", fontsize=14, pad=15, color="#F9FAFB", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="#1F2937", edgecolor="#374151", fontsize=10)
    ax.grid(True)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"ROC curve saved to {save_path}")

    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Tissue-of-Origin Confusion Matrix",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plots a styled confusion matrix heatmap with count and percentage annotations.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix array.
    class_names : list of str
        List of target class names.
    title : str
        Plot title.
    save_path : str or Path, optional
        Filepath to save figure.

    Returns
    -------
    plt.Figure
    """
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)

    # Normalize rows to percentages for display
    cm_norm = cm.astype("float") / (cm.sum(axis=1)[:, np.newaxis] + 1e-12)

    # Format cell text with count and row percentage
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    cmap = sns.dark_palette("#38BDF8", as_cmap=True)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Normalized Recall"},
        ax=ax,
        linewidths=0.5,
        linecolor="#111827",
    )

    ax.set_title(title or "Tissue-of-Origin Confusion Matrix", fontsize=14, pad=15, fontweight="bold", color="#F9FAFB")
    ax.set_xlabel("Predicted Class", fontsize=12, labelpad=10, color="#E5E7EB")
    ax.set_ylabel("True Class", fontsize=12, labelpad=10, color="#E5E7EB")
    plt.xticks(rotation=45, ha="right", color="#E5E7EB")
    plt.yticks(rotation=0, color="#E5E7EB")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Confusion matrix saved to {save_path}")

    return fig


def plot_model_comparison(
    all_results: Dict[str, Dict[str, Any]],
    metric_keys: Optional[List[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Generates a grouped bar chart comparing multiple benchmarked models.

    Parameters
    ----------
    all_results : dict
        Dict mapping model_name -> results_dict (containing 'mean_metrics' or scalar metrics).
    metric_keys : list of str, optional
        Metrics to compare (e.g. ['roc_auc', 'sensitivity', 'specificity', 'f1', 'balanced_accuracy']).
    save_path : str or Path, optional
        Filepath to save figure.

    Returns
    -------
    plt.Figure
    """
    _setup_plot_style()
    if metric_keys is None:
        metric_keys = ["roc_auc", "sensitivity", "specificity", "f1", "balanced_accuracy"]

    model_names = list(all_results.keys())
    data = []

    for m_name in model_names:
        res = all_results[m_name]
        mean_metrics = res.get("mean_metrics", res)
        for m_key in metric_keys:
            # Check key or key_mean
            val = mean_metrics.get(f"{m_key}_mean", mean_metrics.get(m_key, np.nan))
            err = mean_metrics.get(f"{m_key}_std", 0.0)
            data.append({
                "Model": m_name.replace("_", " ").title(),
                "Metric": m_key.replace("_", " ").upper(),
                "Score": float(val),
                "Error": float(err),
            })

    df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    palette = ["#38BDF8", "#F43F5E", "#10B981", "#A855F7"]

    # Bar chart using pandas/seaborn
    sns.barplot(
        data=df,
        x="Metric",
        y="Score",
        hue="Model",
        palette=palette[: len(model_names)],
        ax=ax,
        edgecolor="#111827",
    )

    ax.set_ylim([0.0, 1.05])
    ax.set_ylabel("Metric Value (0 - 1.0)", fontsize=12, labelpad=10, color="#E5E7EB")
    ax.set_xlabel("Evaluation Metric", fontsize=12, labelpad=10, color="#E5E7EB")
    ax.set_title("Model Benchmark Comparison Across Key Metrics", fontsize=14, pad=15, fontweight="bold", color="#F9FAFB")
    ax.legend(frameon=True, facecolor="#1F2937", edgecolor="#374151", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Model comparison chart saved to {save_path}")

    return fig


def generate_evaluation_report(
    binary_results: Optional[Dict[str, Any]] = None,
    multiclass_results: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generates a formatted markdown string report summarizing all benchmark results.

    Parameters
    ----------
    binary_results : dict, optional
        Results dictionary or dict of models for cancer detection (binary).
    multiclass_results : dict, optional
        Results dictionary or dict of models for tissue-of-origin (multiclass).

    Returns
    -------
    str
        Publication-ready markdown benchmark summary.
    """
    report_lines = [
        "# Comprehensive Benchmark & Evaluation Report",
        "**Project:** Machine Learning for Multi-Cancer Detection and Tissue-of-Origin Prediction Using cfDNA 5hmC Methylation",
        "",
    ]

    # Binary Section
    if binary_results:
        report_lines.append("## 1. Cancer vs. Healthy Detection (Binary Task)")
        report_lines.append("")
        report_lines.append("| Model | ROC AUC | Sensitivity | Specificity | F1 Score | Balanced Acc | MCC |")
        report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for m_name, res in binary_results.items():
            metrics = res.get("mean_metrics", res)
            clean_name = m_name.replace("_", " ").title()

            def _fmt(key):
                m = metrics.get(f"{key}_mean", metrics.get(key, None))
                s = metrics.get(f"{key}_std", None)
                if m is None:
                    return "N/A"
                if s is not None and s > 0:
                    return f"{m:.3f} ± {s:.3f}"
                return f"{m:.3f}"

            roc_auc = _fmt("roc_auc")
            sens = _fmt("sensitivity")
            spec = _fmt("specificity")
            f1 = _fmt("f1")
            bal_acc = _fmt("balanced_accuracy")
            mcc = _fmt("mcc")

            report_lines.append(f"| **{clean_name}** | {roc_auc} | {sens} | {spec} | {f1} | {bal_acc} | {mcc} |")

        report_lines.append("")

    # Multiclass Section
    if multiclass_results:
        report_lines.append("## 2. Tissue-of-Origin Prediction (Multi-Class Task)")
        report_lines.append("")
        report_lines.append("| Model | Top-1 Accuracy | Top-3 Accuracy | Macro F1 | Weighted F1 | Balanced Acc | MCC |")
        report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for m_name, res in multiclass_results.items():
            metrics = res.get("mean_metrics", res)
            clean_name = m_name.replace("_", " ").title()

            def _fmt(key):
                m = metrics.get(f"{key}_mean", metrics.get(key, None))
                s = metrics.get(f"{key}_std", None)
                if m is None:
                    return "N/A"
                if s is not None and s > 0:
                    return f"{m:.3f} ± {s:.3f}"
                return f"{m:.3f}"

            top1 = _fmt("top1_accuracy")
            top3 = _fmt("top3_accuracy")
            macro_f1 = _fmt("macro_f1")
            weighted_f1 = _fmt("weighted_f1")
            bal_acc = _fmt("balanced_accuracy")
            mcc = _fmt("mcc")

            report_lines.append(f"| **{clean_name}** | {top1} | {top3} | {macro_f1} | {weighted_f1} | {bal_acc} | {mcc} |")

        report_lines.append("")

    report_lines.append("---")
    report_lines.append("*Report generated automatically by `src.evaluate` module.*")
    return "\n".join(report_lines)
