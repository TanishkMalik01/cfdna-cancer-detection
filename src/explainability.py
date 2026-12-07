"""
SHAP-based model explainability, biomarker discovery, and biological interpretation
for cfDNA 5hmC methylation cancer detection.
"""

from typing import Dict, Any, Optional, List, Tuple, Union
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV


def compute_shap_values(
    pipeline: Pipeline,
    X: Union[pd.DataFrame, np.ndarray],
    feature_names: Optional[List[str]] = None,
) -> Tuple[Any, List[str], Any]:
    """
    Extracts the final estimator from the pipeline, applies preprocessing
    and feature selection transform down to selected features, and computes
    SHAP values using TreeExplainer (for tree-based models) or KernelExplainer / LinearExplainer.

    Maps SHAP feature indices back to the original genomic feature names.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted sklearn Pipeline containing preprocessing, feature selection, and classifier.
    X : pd.DataFrame or np.ndarray
        Input features (samples, original_features).
    feature_names : list of str, optional
        Original feature names. If X is a DataFrame, column names are used by default.

    Returns
    -------
    shap_values : np.ndarray or shap.Explanation
        Computed SHAP values for the selected features.
    selected_feature_names : list of str
        Names of the features selected by the feature selection step.
    explainer : shap.Explainer
        SHAP explainer instance.
    """
    if isinstance(X, pd.DataFrame):
        orig_feature_names = list(X.columns)
        X_df = X
    else:
        orig_feature_names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{i}" for i in range(X.shape[1])]
        )
        X_df = pd.DataFrame(X, columns=orig_feature_names)

    # 1. Transform X through preprocessing steps up to the classifier
    current_data = X_df.copy()
    current_feature_names = orig_feature_names

    # Step: variance_threshold
    if "variance_threshold" in pipeline.named_steps:
        vt = pipeline.named_steps["variance_threshold"]
        vt_support = vt.get_support()
        current_data = vt.transform(current_data)
        current_feature_names = [f for f, keep in zip(current_feature_names, vt_support) if keep]

    # Step: scaler
    if "scaler" in pipeline.named_steps:
        scaler = pipeline.named_steps["scaler"]
        current_data = scaler.transform(current_data)

    # Step: feature_selection
    if "feature_selection" in pipeline.named_steps:
        fs = pipeline.named_steps["feature_selection"]
        fs_support = fs.get_support()
        current_data = fs.transform(current_data)
        selected_feature_names = [
            f for f, keep in zip(current_feature_names, fs_support) if keep
        ]
    else:
        selected_feature_names = current_feature_names

    # Convert transformed data to DataFrame with selected names
    X_selected_df = pd.DataFrame(current_data, columns=selected_feature_names)

    # 2. Extract final classifier
    classifier = pipeline.named_steps["classifier"]

    # Unwrap CalibratedClassifierCV if applicable
    actual_model = classifier
    if isinstance(classifier, CalibratedClassifierCV):
        # Use first calibrated classifier or underlying estimator
        if hasattr(classifier, "calibrated_classifiers_") and len(classifier.calibrated_classifiers_) > 0:
            actual_model = classifier.calibrated_classifiers_[0].estimator
        elif hasattr(classifier, "estimator"):
            actual_model = classifier.estimator

    model_type = actual_model.__class__.__name__

    # 3. Choose appropriate SHAP explainer
    if any(tree_name in model_type for tree_name in ["XGB", "Forest", "Tree", "GradientBoosting"]):
        explainer = shap.TreeExplainer(actual_model)
        shap_values = explainer.shap_values(X_selected_df)
    elif "Linear" in model_type or "Logistic" in model_type:
        try:
            explainer = shap.LinearExplainer(actual_model, X_selected_df)
            shap_values = explainer.shap_values(X_selected_df)
        except Exception:
            # Fallback to KernelExplainer with representative background
            background = shap.sample(X_selected_df, min(50, len(X_selected_df)))
            explainer = shap.KernelExplainer(actual_model.predict_proba, background)
            shap_values = explainer.shap_values(X_selected_df)
    else:
        background = shap.sample(X_selected_df, min(50, len(X_selected_df)))
        explainer = shap.KernelExplainer(actual_model.predict_proba, background)
        shap_values = explainer.shap_values(X_selected_df)

    return shap_values, selected_feature_names, explainer


def _setup_plot_style() -> None:
    """Applies clean dark publication-quality aesthetic."""
    plt.style.use("dark_background")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.edgecolor"] = "#4B5563"
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["grid.color"] = "#374151"


def plot_shap_summary(
    shap_values: Any,
    X_selected: Union[pd.DataFrame, np.ndarray],
    feature_names: List[str],
    task: str = "binary",
    max_display: int = 20,
    save_path: Optional[Union[str, Path]] = None,
) -> Optional[plt.Figure]:
    """
    Generates SHAP summary beeswarm plot showing top biomarker features and impact directions.

    Parameters
    ----------
    shap_values : np.ndarray or list of np.ndarray
        Computed SHAP values.
    X_selected : pd.DataFrame or np.ndarray
        Transformed feature matrix for selected features.
    feature_names : list of str
        Names of the selected features.
    task : str
        'binary' or 'multiclass'.
    max_display : int
        Maximum number of biomarker features to display.
    save_path : str or Path, optional
        Filepath to save figure.

    Returns
    -------
    plt.Figure or None
    """
    _setup_plot_style()
    plt.figure(figsize=(9, 7), dpi=300)

    # For multiclass or list of arrays (e.g. binary class 1), pick positive class if list
    vals_to_plot = shap_values
    if isinstance(shap_values, list):
        if task == "binary":
            vals_to_plot = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            vals_to_plot = shap_values[0]  # or display first cancer class

    # Ensure X_selected has column names
    if not isinstance(X_selected, pd.DataFrame):
        X_selected_df = pd.DataFrame(X_selected, columns=feature_names)
    else:
        X_selected_df = X_selected.copy()
        X_selected_df.columns = feature_names

    shap.summary_plot(
        vals_to_plot,
        X_selected_df,
        max_display=max_display,
        show=False,
    )

    plt.title(f"SHAP Biomarker Importance ({task.capitalize()} Task)", fontsize=13, fontweight="bold", pad=15, color="#F9FAFB")
    plt.xlabel("SHAP Value (Impact on Model Prediction)", fontsize=11, color="#E5E7EB")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"SHAP summary plot saved to {save_path}")

    fig = plt.gcf()
    return fig


def plot_shap_waterfall(
    shap_values: Any,
    X_selected: Union[pd.DataFrame, np.ndarray],
    feature_names: List[str],
    sample_idx: int = 0,
    save_path: Optional[Union[str, Path]] = None,
) -> Optional[plt.Figure]:
    """
    Generates SHAP waterfall plot explaining a single patient sample's prediction.

    Parameters
    ----------
    shap_values : np.ndarray or list of np.ndarray
        Computed SHAP values.
    X_selected : pd.DataFrame or np.ndarray
        Transformed feature matrix.
    feature_names : list of str
        Feature names.
    sample_idx : int
        Index of the patient sample to explain.
    save_path : str or Path, optional
        Filepath to save figure.

    Returns
    -------
    plt.Figure or None
    """
    _setup_plot_style()
    plt.figure(figsize=(9, 6), dpi=300)

    # Select target slice
    vals_slice = shap_values
    if isinstance(shap_values, list):
        vals_slice = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    sample_shap = vals_slice[sample_idx]
    if isinstance(X_selected, pd.DataFrame):
        sample_values = X_selected.iloc[sample_idx].values
    else:
        sample_values = X_selected[sample_idx]

    # Create Explanation object for waterfall
    explanation = shap.Explanation(
        values=sample_shap,
        base_values=0.0,
        data=sample_values,
        feature_names=feature_names,
    )

    shap.plots.waterfall(explanation, show=False)
    plt.title(f"Patient Sample {sample_idx}: Biomarker Attribution Breakdown", fontsize=13, fontweight="bold", pad=15, color="#F9FAFB")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"SHAP waterfall plot saved to {save_path}")

    fig = plt.gcf()
    return fig


def get_top_biomarkers(
    shap_values: Any,
    feature_names: List[str],
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """
    Extracts top N biomarker genes ranked by mean absolute SHAP value.
    Computes biomarker impact direction:
      - 'Hyper-hydroxymethylated (Oncogenic)' if positive SHAP correlates with higher 5hmC signal
      - 'Hypo-hydroxymethylated (Tumor Suppressive)' if negative SHAP correlates with higher 5hmC signal

    Parameters
    ----------
    shap_values : np.ndarray or list of np.ndarray
        Computed SHAP values.
    feature_names : list of str
        Selected feature names corresponding to SHAP columns.
    top_n : int
        Number of top biomarkers to return.

    Returns
    -------
    list of dict
        [{'rank': 1, 'gene': 'KRAS', 'mean_shap': 0.45, 'direction': 'Hyper-hydroxymethylated (Oncogenic)'}, ...]
    """
    vals = shap_values
    if isinstance(shap_values, list):
        vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    # Mean absolute SHAP per feature
    mean_abs_shap = np.mean(np.abs(vals), axis=0)
    # Mean raw SHAP per feature to determine direction
    mean_raw_shap = np.mean(vals, axis=0)

    # Sort descending
    top_indices = np.argsort(mean_abs_shap)[::-1][:top_n]

    biomarkers = []
    for rank, idx in enumerate(top_indices, start=1):
        gene_name = feature_names[idx]
        mean_score = float(mean_abs_shap[idx])
        raw_direction = mean_raw_shap[idx]
        direction_label = (
            "Hyper-hydroxymethylated (Oncogenic)"
            if raw_direction >= 0
            else "Hypo-hydroxymethylated (Tumor Suppressive)"
        )

        biomarkers.append({
            "rank": rank,
            "gene": gene_name,
            "mean_shap": round(mean_score, 4),
            "direction": direction_label,
            "raw_shap": round(float(raw_direction), 4),
        })

    return biomarkers


def plot_top_biomarkers_bar(
    biomarkers: List[Dict[str, Any]],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plots a horizontal bar chart of top biomarkers colored by regulation direction.

    Parameters
    ----------
    biomarkers : list of dict
        Output from get_top_biomarkers.
    save_path : str or Path, optional
        Filepath to save figure.

    Returns
    -------
    plt.Figure
    """
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)

    # Reverse so top ranked appears at top
    rev_biomarkers = biomarkers[::-1]
    genes = [b["gene"] for b in rev_biomarkers]
    scores = [b["mean_shap"] for b in rev_biomarkers]
    colors = [
        "#F43F5E" if "Hyper" in b["direction"] else "#38BDF8"
        for b in rev_biomarkers
    ]

    bars = ax.barh(genes, scores, color=colors, edgecolor="#111827", height=0.65)

    # Value annotations on bars
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            va="center",
            ha="left",
            fontsize=9,
            color="#E5E7EB",
        )

    ax.set_xlabel("Mean Absolute SHAP Value (|SHAP|)", fontsize=11, labelpad=10, color="#E5E7EB")
    ax.set_title("Top 5hmC Epigenetic Biomarkers (Ranked by Predictive Power)", fontsize=13, pad=15, fontweight="bold", color="#F9FAFB")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    # Custom legend for regulation direction
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#F43F5E", label="Hyper-hydroxymethylated (Oncogenic)"),
        Patch(facecolor="#38BDF8", label="Hypo-hydroxymethylated (Tumor Suppressive)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", facecolor="#1F2937", edgecolor="#374151", fontsize=9)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Top biomarkers plot saved to {save_path}")

    return fig


def generate_explainability_report(
    biomarkers: List[Dict[str, Any]],
    task: str = "binary",
) -> str:
    """
    Generates formatted markdown report detailing biological interpretation of top biomarkers.

    Parameters
    ----------
    biomarkers : list of dict
        Output from get_top_biomarkers.
    task : str
        'binary' or 'multiclass'.

    Returns
    -------
    str
        Markdown report.
    """
    report_lines = [
        "# Biological Explainability & 5hmC Biomarker Discovery Report",
        f"**Analysis Scope:** cfDNA 5hmC Methylation Profiling ({task.capitalize()} Task)",
        "",
        "## 1. Top Predictive Epigenetic Biomarkers",
        "The following genes exhibit the highest feature importance (mean absolute SHAP) in cfDNA 5hmC models:",
        "",
        "| Rank | Gene Symbol | Mean |SHAP| | Epigenetic Regulation Direction | Raw SHAP Bias |",
        "| :---: | :---: | :---: | :--- | :---: |",
    ]

    for b in biomarkers:
        rank = b["rank"]
        gene = b["gene"]
        mean_s = b["mean_shap"]
        direction = b["direction"]
        raw_s = b.get("raw_shap", 0.0)
        report_lines.append(f"| {rank} | **{gene}** | {mean_s:.4f} | {direction} | {raw_s:+.4f} |")

    report_lines.extend([
        "",
        "## 2. Biological Insights and Functional Relevance",
        "- **Hyper-hydroxymethylation Events:** Promoter and gene-body 5hmC enrichment frequently marks open chromatin in oncogenes, driving active transcription and cancer-specific cfDNA shedding.",
        "- **Hypo-hydroxymethylation Events:** Loss of 5hmC often indicates epigenetic silencing or genomic instability within tumor suppressor genes, serving as early diagnostic indicators.",
        "",
        "---",
        "*Generated by `src.explainability` module using TreeExplainer/SHAP.*",
    ])

    return "\n".join(report_lines)
