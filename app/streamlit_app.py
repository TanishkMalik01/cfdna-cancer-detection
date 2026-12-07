"""
Main Interactive Streamlit Web Application for Multi-Cancer Detection
and Tissue-of-Origin Prediction Using cfDNA 5hmC Methylation.
"""

import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

# Setup python path so src modules import reliably
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Safe module imports with graceful fallbacks
try:
    from src.data_loader import load_data
    from src.evaluate import (
        compute_binary_metrics,
        compute_multiclass_metrics,
    )
    from src.explainability import (
        compute_shap_values,
        get_top_biomarkers,
    )
    from src.models import (
        load_model,
        save_model,
        train_all_models,
    )
except ImportError as err:
    st.error(f"Error importing internal scientific modules: {err}")

# Set wide layout and page configuration
st.set_page_config(
    page_title="cfDNA 5hmC Diagnostic Workbench",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Biological knowledge base for ~20 top cancer-associated epigenetic genes
GENE_BIOLOGICAL_CONTEXT = {
    "KRAS": "Proto-oncogene GTPase; frequently mutated and hyper-hydroxymethylated in pancreatic ductal adenocarcinoma (>90%) and colorectal cancers.",
    "TP53": "Core tumor suppressor ('guardian of the genome'); regulates DNA repair and apoptosis; universally altered across gastrointestinal malignancies.",
    "APC": "Tumor suppressor in the Wnt/beta-catenin pathway; hallmark early driver gene in colorectal adenoma-to-carcinoma progression.",
    "SMAD4": "Key downstream mediator in TGF-beta signaling; critical driver in pancreatic cancer metastasis and advanced gastric tumors.",
    "BRAF": "Serine/threonine kinase in the MAPK cascade; diagnostic marker for colorectal microsatellite instability and papillary thyroid carcinoma.",
    "EGFR": "Receptor tyrosine kinase driving proliferation; epigenetic alterations found across gastrointestinal carcinomas.",
    "PIK3CA": "Catalytic subunit of PI3K; drives downstream AKT/mTOR oncogenic growth across colorectal, gastric, and liver cancers.",
    "PTEN": "Phosphatase tumor suppressor countering PI3K signaling; frequent epigenetic downregulation in multiple solid tumors.",
    "GPC3": "Glypican-3 cell-surface heparan sulfate proteoglycan; sensitive oncofetal diagnostic biomarker for hepatocellular carcinoma.",
    "AFP": "Alpha-fetoprotein oncofetal serum biomarker; strongly elevated in primary hepatocellular carcinoma.",
    "ALB": "Liver-specific albumin expression locus; epigenetic silencing indicates loss of hepatocellular differentiation.",
    "TG": "Thyroglobulin gene; lineage-specific marker for thyroid follicular and papillary thyroid carcinomas.",
    "TSHR": "Thyroid stimulating hormone receptor; altered 5hmC modification is characteristic of differentiated thyroid cancer.",
    "MUC16": "Mucin-16 (CA-125); heavily glycosylated surface protein overexpressed in gastrointestinal and pancreatic adenocarcinomas.",
    "CA19-9": "Sialyl Lewis A antigen epitope; primary serum carbohydrate biomarker for pancreatic and biliary neoplasms.",
    "CDH1": "E-cadherin adhesion molecule; germline and somatic silencing drives diffuse gastric cancer and epithelial-mesenchymal transition (EMT).",
    "MLH1": "DNA mismatch repair gene; promoter hypermethylation triggers microsatellite instability (MSI-H) in colorectal and gastric cancers.",
    "TET2": "Methylcytosine dioxygenase catalyzing 5mC to 5hmC conversion; key driver of genome-wide hydroxymethylome deregulation.",
    "DNMT1": "Maintenance DNA methyltransferase; coordinates with TET enzymes to balance methylation/hydroxymethylation dynamics in cancer.",
    "BRCA1": "DNA double-strand break repair endonuclease; epigenetic dysregulation disrupts genomic stability in familial and sporadic cancers.",
    "VHL": "von Hippel-Lindau tumor suppressor; targets HIF transcription factors for ubiquitin-mediated degradation.",
}


# ---------------------------------------------------------
# Custom CSS Loader
# ---------------------------------------------------------
def load_css() -> None:
    css_path = CURRENT_DIR / "assets" / "style.css"
    if css_path.exists():
        with open(css_path, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.markdown(
            "<style>.stApp { background-color: #F8F7F4; color: #141413; }</style>",
            unsafe_allow_html=True,
        )


load_css()


# ---------------------------------------------------------
# Model and Data Persistence / Training Cache
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def ensure_dataset_and_models():
    """
    Ensures dataset is loaded and models are trained and saved.
    Runs self-contained: if models don't exist in saved_models/, trains them.
    """
    saved_dir = PROJECT_ROOT / "saved_models"
    saved_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    X_df, y_binary, y_multiclass, metadata_df = load_data(
        use_mock=True,
        mock_dir=str(PROJECT_ROOT / "data" / "mock"),
    )

    models_needed = ["xgboost", "random_forest", "svm", "logistic_regression"]
    tasks = ["binary", "multiclass"]

    # Check if models exist
    missing_models = False
    for m in models_needed:
        for t in tasks:
            p = saved_dir / f"{m}_{t}_pipeline.joblib"
            if not p.exists():
                missing_models = True
                break

    benchmark_results: Dict[str, Dict[str, Any]] = {"binary": {}, "multiclass": {}}

    if not missing_models:
        try:
            for t in tasks:
                for m in models_needed:
                    pipe = load_model(m, t, model_dir=saved_dir)
                    preds = pipe.predict(X_df)
                    probs = pipe.predict_proba(X_df)

                    if t == "binary":
                        classes = getattr(pipe.named_steps["classifier"], "classes_", [0, 1])
                        pos_idx = 1 if len(classes) > 1 and classes[1] == 1 else -1
                        y_prob_eval = probs[:, pos_idx] if pos_idx >= 0 else probs[:, -1]
                        metrics = compute_binary_metrics(y_binary, preds, y_prob_eval)
                        benchmark_results["binary"][m] = {
                            "model_name": m,
                            "task": t,
                            "fitted_pipeline": pipe,
                            "predictions": preds,
                            "probabilities": y_prob_eval,
                            "mean_metrics": {
                                "accuracy_mean": metrics["accuracy"],
                                "balanced_accuracy_mean": metrics["balanced_accuracy"],
                                "f1_mean": metrics["f1"],
                                "roc_auc_mean": metrics["roc_auc"],
                                "mcc_mean": metrics["mcc"],
                                "sensitivity_mean": metrics["sensitivity"],
                                "specificity_mean": metrics["specificity"],
                            },
                            "metrics_raw": metrics,
                        }
                    else:
                        classes = list(np.sort(np.unique(y_multiclass)))
                        if np.issubdtype(preds.dtype, np.integer):
                            preds = np.array([classes[p] if 0 <= p < len(classes) else str(p) for p in preds])
                        metrics = compute_multiclass_metrics(y_multiclass, preds, probs, list(classes))
                        benchmark_results["multiclass"][m] = {
                            "model_name": m,
                            "task": t,
                            "fitted_pipeline": pipe,
                            "predictions": preds,
                            "probabilities": probs,
                            "classes_": classes,
                            "mean_metrics": {
                                "balanced_accuracy_mean": metrics["balanced_accuracy"],
                                "macro_f1_mean": metrics["macro_f1"],
                                "mcc_mean": metrics["mcc"],
                                "top1_accuracy_mean": metrics["top1_accuracy"],
                                "top3_accuracy_mean": metrics["top3_accuracy"],
                            },
                            "metrics_raw": metrics,
                        }
        except Exception:
            # Cross-version joblib/numpy/sklearn mismatch (e.g. cloud deploy): re-fit cleanly for host runtime
            benchmark_results = {"binary": {}, "multiclass": {}}
            missing_models = True

    if missing_models:
        status_box = st.empty()
        progress_bar = st.progress(0.0)

        status_box.info("First run in this environment: fitting Binary Cancer Detection models...")
        bin_results = train_all_models(X_df, y_binary, task="binary", n_splits=5, random_state=42)
        progress_bar.progress(0.5)

        for m_name, res in bin_results.items():
            save_model(res["fitted_pipeline"], m_name, "binary", output_dir=saved_dir)
            benchmark_results["binary"][m_name] = res

        status_box.info("Fitting Multi-Class Tissue-of-Origin models...")
        multi_results = train_all_models(X_df, y_multiclass, task="multiclass", n_splits=5, random_state=42)
        progress_bar.progress(1.0)

        for m_name, res in multi_results.items():
            save_model(res["fitted_pipeline"], m_name, "multiclass", output_dir=saved_dir)
            benchmark_results["multiclass"][m_name] = res

        status_box.empty()
        progress_bar.empty()

    return X_df, y_binary, y_multiclass, metadata_df, benchmark_results


# ---------------------------------------------------------
# Load Sample Profiles
# ---------------------------------------------------------
def load_sample_profiles() -> List[Dict[str, Any]]:
    prof_path = CURRENT_DIR / "sample_profiles.json"
    if prof_path.exists():
        with open(prof_path, "r") as f:
            return json.load(f)
    return []


# Load Resources
with st.spinner("Loading cohort data and pre-trained models..."):
    X_df, y_binary, y_multiclass, metadata_df, benchmark_results = ensure_dataset_and_models()
    sample_profiles = load_sample_profiles()


# ---------------------------------------------------------
# Shared Constants & Editorial Data-Viz Tokens
# ---------------------------------------------------------
NAV_VIEWS: List[str] = [
    "Patient Diagnosis",
    "Biomarker Explorer",
    "Model Benchmarks",
    "Dataset & Cohort",
]
MODEL_KEYS: List[str] = ["xgboost", "random_forest", "svm", "logistic_regression"]
MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "xgboost": "XGBoost (Gradient Boosted Trees)",
    "random_forest": "Random Forest Classifier",
    "svm": "Calibrated Linear SVM",
    "logistic_regression": "Sparse L1-Logistic Regression",
}
MODEL_SHORT_NAMES: Dict[str, str] = {
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "svm": "Linear SVM",
    "logistic_regression": "L1-Logistic Regression",
}

INK_PRIMARY = "#141413"
INK_MUTED = "#57534E"
INK_SUBTLE = "#78716C"
GRID_HAIRLINE = "#E2E0D8"
COBALT = "#1E40AF"
CRIMSON = "#B91C1C"
FOREST = "#15803D"
OCHRE = "#B45309"
STONE_BAR = "#D6D3CD"

FONT_SANS = '"Google Sans Flex", "Adwaita Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
FONT_MONO = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'

MODEL_COLORS: Dict[str, str] = {
    "xgboost": "#1E40AF",
    "random_forest": "#64748B",
    "svm": "#0F766E",
    "logistic_regression": "#B45309",
}
TISSUE_COLORS: Dict[str, str] = {
    "Healthy": "#0F766E",
    "Colorectal": "#1E40AF",
    "Gastric": "#3B82F6",
    "Pancreatic": "#64748B",
    "Liver": "#B45309",
    "Thyroid": "#9A3412",
}
EDITORIAL_HEATMAP_SCALE: List[List[Any]] = [
    [0.0, "#F0EFEA"],
    [0.45, "#93C5FD"],
    [1.0, "#1E40AF"],
]

primary_binary_model = benchmark_results["binary"]["xgboost"]["fitted_pipeline"]
primary_multi_model = benchmark_results["multiclass"]["xgboost"]["fitted_pipeline"]


# ---------------------------------------------------------
# Shared Charting & Inference Helpers
# ---------------------------------------------------------
def _stretch_kwargs(widget_fn: Any) -> Dict[str, Any]:
    """Uses `width='stretch'` on newer Streamlit while remaining compatible with >=1.28."""
    params = inspect.signature(widget_fn).parameters
    if "width" in params and ("use_container_width" not in params or hasattr(st, "segmented_control")):
        return {"width": "stretch"}
    return {"use_container_width": True}


def _editorial_axis(
    title: Optional[str] = None,
    tick_size: int = 11,
    font_family: str = FONT_SANS,
    tick_color: str = INK_SUBTLE,
    **extra: Any,
) -> Dict[str, Any]:
    """Builds understated light-paper Plotly axis formatting."""
    axis_cfg: Dict[str, Any] = {
        "gridcolor": GRID_HAIRLINE,
        "zerolinecolor": "#CFCBC0",
        "linecolor": GRID_HAIRLINE,
        "tickfont": dict(size=tick_size, color=tick_color, family=font_family),
    }
    if title is not None:
        axis_cfg["title"] = dict(text=title, font=dict(size=11.5, color=INK_MUTED, family=FONT_SANS))
    axis_cfg.update(extra)
    return axis_cfg


def apply_editorial_layout(
    fig: go.Figure, height: int, margin: Optional[Dict[str, int]] = None, **extra_layout: Any
) -> go.Figure:
    """Applies transparent paper background and clean ink typography across Plotly charts."""
    layout_kwargs: Dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": margin or dict(l=12, r=16, t=12, b=16),
        "height": height,
        "font": dict(color=INK_PRIMARY, family=FONT_SANS, size=12),
    }
    layout_kwargs.update(extra_layout)
    fig.update_layout(**layout_kwargs)
    return fig


def render_plotly_chart(fig: go.Figure, key: str) -> None:
    """Renders a Plotly chart with responsive width, stable key, and disabled modebar."""
    st.plotly_chart(
        fig,
        key=key,
        config={"displayModeBar": False, "staticPlot": False},
        **_stretch_kwargs(st.plotly_chart),
    )


def decode_multiclass_labels(raw_classes: List[Any], sorted_classes: List[str]) -> List[str]:
    """Maps integer-encoded multiclass labels back to tissue strings when needed."""
    return [
        str(sorted_classes[int(c)])
        if isinstance(c, (int, np.integer)) and 0 <= int(c) < len(sorted_classes)
        else str(c)
        for c in raw_classes
    ]


def extract_positive_cancer_probability(pipeline: Any, features: pd.DataFrame) -> float:
    """Computes positive (malignant) probability from a fitted binary pipeline."""
    probs = pipeline.predict_proba(features)[0]
    clf_classes = getattr(pipeline.named_steps["classifier"], "classes_", [0, 1])
    pos_idx = 1 if len(clf_classes) > 1 and clf_classes[1] == 1 else -1
    return float(probs[pos_idx] if pos_idx >= 0 else probs[-1])


def compute_confidence_assessment(
    cancer_prob: float, is_cancer_pred: bool, prob_margin: float
) -> str:
    """Calculates qualitative prediction confidence tier."""
    if cancer_prob > 0.85 or (not is_cancer_pred and cancer_prob < 0.15) or prob_margin > 0.40:
        return "High"
    if cancer_prob > 0.65 or (not is_cancer_pred and cancer_prob < 0.35) or prob_margin > 0.20:
        return "Medium"
    return "Low"


def transform_patient_features(pipeline: Any, patient_features: pd.DataFrame) -> np.ndarray:
    """Projects raw 5hmC features through variance threshold, scaler, and L1 feature selection."""
    transformed = patient_features.copy()
    for step_name in ("variance_threshold", "scaler", "feature_selection"):
        step = pipeline.named_steps.get(step_name)
        if step is not None:
            transformed = step.transform(transformed)
    return np.asarray(transformed)


@st.cache_data(show_spinner=False)
def get_cached_shap_analysis() -> Tuple[Any, List[str], List[Dict[str, Any]]]:
    """Computes and caches SHAP attributions and Top-20 biomarkers on 60 representative samples."""
    sample_subset = X_df.iloc[:60]
    shap_vals, selected_genes, _ = compute_shap_values(pipeline=primary_binary_model, X=sample_subset)
    top_biomarkers = get_top_biomarkers(shap_vals, selected_genes, top_n=20)
    return shap_vals, selected_genes, top_biomarkers


# ---------------------------------------------------------
# Sidebar, Masthead & Underline Navigation
# ---------------------------------------------------------
def render_sidebar(
    features_df: pd.DataFrame, profiles: List[Dict[str, Any]]
) -> Tuple[int, str, str, Optional[str], Optional[Dict[str, Any]]]:
    """Renders quiet sidebar control rail, cohort-filtered patient selector, team attribution, and notes."""
    selected_profile_meta: Optional[Dict[str, Any]] = None
    with st.sidebar:
        st.markdown(
            """
            <div class="rail-brand">
                <div class="rail-title">cfDNA Detect</div>
                <div class="rail-sub">5hmC Liquid Biopsy Workbench</div>
            </div>
            <div class="rail-label">Sample Selection</div>
            """,
            unsafe_allow_html=True,
        )

        input_mode = st.radio(
            "Selection Mode",
            ["Pre-loaded Clinical Cohort", "Random Cohort Patient", "Patient Index Slider"],
            index=0,
            key="sidebar_patient_mode",
        )

        selected_sample_idx = 0
        selected_profile_desc: Optional[str] = None
        patient_id_str = "SAMPLE_000"
        patient_title_str = "Cohort Sample #0"

        if input_mode == "Pre-loaded Clinical Cohort" and profiles:
            cohort_filter = st.selectbox(
                "Cohort Filter",
                ["All Cohorts", "Colorectal", "Gastric", "Pancreatic", "Liver", "Thyroid", "Healthy"],
                key="sidebar_cohort_filter",
            )
            filtered_profiles = (
                profiles
                if cohort_filter == "All Cohorts"
                else [p for p in profiles if p.get("true_label") == cohort_filter]
            )
            if not filtered_profiles:
                filtered_profiles = profiles

            profile_options = [p["name"] for p in filtered_profiles]
            chosen_name = st.selectbox(
                f"Patient Profile ({len(filtered_profiles)})",
                profile_options,
                key="sidebar_profile_select",
            )
            chosen_profile = filtered_profiles[profile_options.index(chosen_name)]
            selected_sample_idx = min(int(chosen_profile["sample_index"]), len(features_df) - 1)
            selected_profile_desc = chosen_profile["description"]
            patient_title_str = chosen_profile["name"]
            patient_id_str = chosen_profile["id"]
            selected_profile_meta = chosen_profile

            demographics = " · ".join(
                str(v)
                for v in (
                    chosen_profile.get("id"),
                    f"{chosen_profile['age']}{chosen_profile.get('sex', '')}" if chosen_profile.get("age") else None,
                    chosen_profile.get("stage"),
                )
                if v
            )
            markers = chosen_profile.get("clinical_markers")
            meta_line = f"{demographics}<br>{markers}" if markers else demographics
            st.markdown(f'<div class="rail-patient-meta">{meta_line}</div>', unsafe_allow_html=True)

        elif input_mode == "Random Cohort Patient":
            if st.button("Draw Random Patient", key="sidebar_random_btn", **_stretch_kwargs(st.button)):
                st.session_state["random_patient_idx"] = int(np.random.randint(0, len(features_df)))
            selected_sample_idx = min(int(st.session_state.get("random_patient_idx", 12)), len(features_df) - 1)
            patient_id_str = f"PATIENT_RND_{selected_sample_idx:03d}"
            patient_title_str = f"Random Sample #{selected_sample_idx}"
            selected_profile_desc = "Selected at random from the validation cohort dataset."

        else:
            selected_sample_idx = st.slider(
                "Sample Index", 0, len(features_df) - 1, min(92, len(features_df) - 1), key="sidebar_slider"
            )
            patient_id_str = f"SAMPLE_{selected_sample_idx:03d}"
            patient_title_str = f"Cohort Sample #{selected_sample_idx}"
            selected_profile_desc = "Selected via numeric cohort index."

        st.markdown("---")
        st.markdown(
            """
            <div class="rail-label">Research Group</div>
            <div class="rail-credits">
                <strong>Investigators</strong><br>
                Vansh Sharma · Shobit Yadav · Tanishk Malik<br><br>
                <strong>Faculty Advisor</strong><br>
                Mr. Sharyar Malik<br><br>
                Department of IT · IPEC Ghaziabad<br>
                B.Tech Final Year Project
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
        with st.expander("Cohort Notes"):
            st.markdown(
                "Multi-cancer screening and tissue-of-origin localization using plasma "
                "5-hydroxymethylcytosine (5hmC) fragmentomic and gene-body features.\n\n"
                "Evaluated on a 300-sample synthetic cohort structured after NCBI GEO GSE89570."
            )

    return selected_sample_idx, patient_id_str, patient_title_str, selected_profile_desc, selected_profile_meta


def render_masthead() -> None:
    """Renders compact editorial serif masthead without enclosing boxes."""
    st.markdown(
        """
        <div class="masthead">
            <div class="masthead-kicker">Plasma cfDNA 5hmC · GSE89570 · 300 Samples · 5,000 Loci</div>
            <h1 class="masthead-title">Multi-Cancer Detection &amp; Tissue-of-Origin</h1>
            <p class="masthead-sub">Non-invasive screening and anatomical localization across five tumor types using cell-free DNA hydroxymethylation signatures.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _select_view(view_name: str) -> None:
    """Updates active view cleanly on button click without double reruns."""
    st.session_state["active_view"] = view_name


def render_navigation() -> str:
    """Renders crisp editorial underline tabs with lazy view execution."""
    active = st.session_state.get("active_view", NAV_VIEWS[0])
    if active not in NAV_VIEWS:
        active = NAV_VIEWS[0]

    container_params = inspect.signature(st.container).parameters
    if "horizontal" in container_params and "key" in container_params:
        with st.container(key="nav_strip", horizontal=True, gap="small"):
            for view_name in NAV_VIEWS:
                btn_type = "primary" if view_name == active else "tertiary"
                btn_key = f"nav_btn_{view_name.lower().replace(' ', '_').replace('&', 'and')}"
                st.button(
                    view_name,
                    key=btn_key,
                    type=btn_type,
                    on_click=_select_view,
                    args=(view_name,),
                )
    else:
        active = st.radio(
            "View",
            options=NAV_VIEWS,
            index=NAV_VIEWS.index(active),
            horizontal=True,
            label_visibility="collapsed",
            key="nav_radio_fallback",
        )
        st.session_state["active_view"] = active

    return str(st.session_state.get("active_view", NAV_VIEWS[0]))


# ---------------------------------------------------------
# View 1: Patient Diagnosis (Asymmetric Lab Report Layout)
# ---------------------------------------------------------
def render_patient_diagnosis_tab(
    selected_sample_idx: int,
    patient_id_str: str,
    patient_title_str: str,
    selected_profile_desc: Optional[str],
    selected_profile_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Renders asymmetric clinical finding, probability threshold track, 6-class TOO differential, and 4-model ledger."""
    patient_features = X_df.iloc[[selected_sample_idx]]
    patient_true_multi = str(y_multiclass.iloc[selected_sample_idx])

    cancer_prob = extract_positive_cancer_probability(primary_binary_model, patient_features)
    is_cancer_pred = cancer_prob >= 0.5

    multi_probs = primary_multi_model.predict_proba(patient_features)[0]
    sorted_tissue_classes = list(np.sort(np.unique(y_multiclass)))
    raw_multi_classes = list(getattr(primary_multi_model, "classes_", sorted_tissue_classes))
    multi_classes = decode_multiclass_labels(raw_multi_classes, sorted_tissue_classes)

    class_prob_pairs = sorted(zip(multi_classes, multi_probs), key=lambda x: x[1], reverse=True)
    top1_class, top1_prob = class_prob_pairs[0]
    _, top2_prob = class_prob_pairs[1] if len(class_prob_pairs) > 1 else ("", 0.0)

    prob_margin = float(top1_prob - top2_prob)
    confidence_level = compute_confidence_assessment(cancer_prob, is_cancer_pred, prob_margin)
    too_display = top1_class if is_cancer_pred else "Healthy Control"

    # Top Asymmetric Split: Clinical Summary (left) + Malignancy Score Sheet (right)
    col_case, col_score = st.columns([1.55, 1], gap="large")

    with col_case:
        status_color = CRIMSON if is_cancer_pred else FOREST
        finding_text = (
            f"Malignant signal — {top1_class} origin"
            if is_cancer_pred
            else "Healthy baseline — No cancer signal"
        )
        notes_html = (
            f'<div class="case-notes">{selected_profile_desc}</div>'
            if selected_profile_desc
            else ""
        )
        kicker_parts = [patient_id_str, patient_title_str]
        if selected_profile_meta:
            if selected_profile_meta.get("age"):
                kicker_parts.append(f"{selected_profile_meta['age']}{selected_profile_meta.get('sex', '')}")
            if selected_profile_meta.get("stage"):
                kicker_parts.append(str(selected_profile_meta["stage"]))
            if selected_profile_meta.get("clinical_markers"):
                kicker_parts.append(str(selected_profile_meta["clinical_markers"]))
        kicker_str = " &middot; ".join(kicker_parts)

        st.markdown(
            f"""
            <div class="case-kicker">{kicker_str}</div>
            <div class="case-finding" style="color: {INK_PRIMARY};">
                <span class="status-dot" style="background: {status_color};"></span>
                <span>{finding_text}</span>
            </div>
            {notes_html}
            <div class="spec-strip">
                <div class="spec-item">
                    <span class="spec-label">Screening Call</span>
                    <span class="spec-val" style="color: {status_color};">{"Malignant" if is_cancer_pred else "Healthy"}</span>
                </div>
                <div class="spec-item">
                    <span class="spec-label">Tissue of Origin</span>
                    <span class="spec-val">{too_display} ({top1_prob * 100:.1f}%)</span>
                </div>
                <div class="spec-item">
                    <span class="spec-label">Ground Truth</span>
                    <span class="spec-val">{patient_true_multi}</span>
                </div>
                <div class="spec-item">
                    <span class="spec-label">Confidence</span>
                    <span class="spec-val">{confidence_level} ({prob_margin * 100:.1f}% margin)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_score:
        risk_color = FOREST if cancer_prob < 0.30 else (OCHRE if cancer_prob < 0.60 else CRIMSON)
        fill_pct = max(1.5, min(100.0, cancer_prob * 100.0))
        st.markdown(
            f"""
            <div class="score-sheet">
                <div class="spec-label">Malignancy Probability · XGBoost</div>
                <div class="score-figure" style="color: {risk_color};">{cancer_prob * 100:.1f}%</div>
                <div class="score-caption">Decision threshold 50.0% · High risk &ge; 60%</div>
                <div class="risk-track-wrap">
                    <div class="risk-track">
                        <div class="risk-fill" style="width: {fill_pct:.1f}%; background: {risk_color};"></div>
                        <div class="risk-threshold"></div>
                    </div>
                    <div class="risk-scale">
                        <span>0%</span>
                        <span>50% threshold</span>
                        <span>100%</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Lower Asymmetric Split: 6-Class TOO Differential (left) + Inline 4-Model Ledger (right)
    col_too, col_consensus = st.columns([1.3, 1], gap="large")

    with col_too:
        st.markdown(
            '<div class="panel-title">Tissue-of-Origin Differential</div>'
            '<div class="panel-sub">Posterior probability across all 6 cohort classes (multi-class XGBoost)</div>',
            unsafe_allow_html=True,
        )
        too_labels_rev = [pair[0] for pair in class_prob_pairs][::-1]
        too_values_rev = [float(pair[1] * 100) for pair in class_prob_pairs][::-1]
        top_highlight = FOREST if (not is_cancer_pred and top1_class == "Healthy") else COBALT
        bar_colors = [top_highlight if lbl == top1_class else STONE_BAR for lbl in too_labels_rev]

        fig_too = go.Figure(
            go.Bar(
                x=too_values_rev,
                y=too_labels_rev,
                orientation="h",
                width=0.52,
                marker=dict(color=bar_colors),
                text=[f" {v:.1f}%" for v in too_values_rev],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11.5, color=INK_PRIMARY, family=FONT_MONO),
            )
        )
        apply_editorial_layout(
            fig_too,
            height=265,
            margin=dict(l=8, r=58, t=6, b=22),
            xaxis=_editorial_axis("Posterior Probability (%)", range=[0, 114]),
            yaxis=_editorial_axis(tick_size=12, showgrid=False, tickfont=dict(size=12, color=INK_PRIMARY, family=FONT_SANS)),
        )
        render_plotly_chart(fig_too, key="diag_too_bar")

    with col_consensus:
        st.markdown(
            '<div class="panel-title">Ensemble Architecture Consensus</div>'
            '<div class="panel-sub">Independent binary screening calls across 4 trained models</div>',
            unsafe_allow_html=True,
        )

        ledger_html_parts: List[str] = []
        cancer_votes = 0
        for mk in MODEL_KEYS:
            pipe = benchmark_results["binary"][mk]["fitted_pipeline"]
            model_prob = extract_positive_cancer_probability(pipe, patient_features)
            model_is_cancer = model_prob >= 0.5
            cancer_votes += int(model_is_cancer)
            tag_cls = "call-mal" if model_is_cancer else "call-ben"
            tag_txt = "Malignant" if model_is_cancer else "Healthy"
            ledger_html_parts.append(
                f"""
                <div class="ledger-row">
                    <span class="ledger-name">{MODEL_SHORT_NAMES[mk]}</span>
                    <span class="ledger-meta">
                        <span style="color: {INK_MUTED};">{model_prob * 100:.1f}%</span>
                        <span class="call-tag {tag_cls}">{tag_txt}</span>
                    </span>
                </div>
                """
            )

        majority_label = "Malignant" if cancer_votes >= 2 else "Healthy"
        st.markdown("".join(ledger_html_parts), unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-size: 0.8rem; color: {INK_SUBTLE}; margin-top: 10px;">'
            f'Consensus: <strong style="color: {INK_PRIMARY};">{cancer_votes} of 4</strong> models positive '
            f'(majority call: {majority_label}).</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------
# View 2: Biomarker Explorer (XAI)
# ---------------------------------------------------------
def render_biomarker_explorer_tab(
    selected_sample_idx: int, patient_id_str: str, patient_title_str: str
) -> None:
    """Renders SHAP global importance, patient log-odds attribution, gene context, and ranking table."""
    patient_features = X_df.iloc[[selected_sample_idx]]

    st.markdown(
        '<div class="section-intro">Shapley Additive exPlanations (SHAP) quantify each 5hmC locus contribution toward malignancy classification globally across the cohort and for the selected sample.</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Computing SHAP feature attributions..."):
        _, selected_genes, top_biomarkers = get_cached_shap_analysis()

    col_xai_left, col_xai_right = st.columns([1.15, 1], gap="large")

    with col_xai_left:
        st.markdown(
            '<div class="panel-title">Global 5hmC Biomarker Importance (Top 20)</div>'
            '<div class="panel-sub">Mean absolute SHAP impact across 60 representative samples</div>',
            unsafe_allow_html=True,
        )
        df_top = pd.DataFrame(top_biomarkers)
        df_top["clean_gene"] = df_top["gene"].str.replace("gene_", "", regex=False)
        df_top_sorted = df_top.sort_values(by="mean_shap", ascending=True)

        n_bars = len(df_top_sorted)
        bar_shades = [COBALT if idx >= n_bars - 3 else "#64748B" for idx in range(n_bars)]

        fig_shap_bar = go.Figure(
            go.Bar(
                x=df_top_sorted["mean_shap"],
                y=df_top_sorted["clean_gene"],
                orientation="h",
                width=0.65,
                marker=dict(color=bar_shades),
                text=[f" {v:.4f}" for v in df_top_sorted["mean_shap"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10.5, color=INK_PRIMARY, family=FONT_MONO),
            )
        )
        max_shap = float(df_top_sorted["mean_shap"].max()) if n_bars else 1.0
        apply_editorial_layout(
            fig_shap_bar,
            height=540,
            margin=dict(l=8, r=64, t=6, b=24),
            xaxis=_editorial_axis("Mean |SHAP Value|", range=[0, max_shap * 1.24]),
            yaxis=_editorial_axis(tick_size=11, showgrid=False, font_family=FONT_MONO, tick_color=INK_PRIMARY),
        )
        render_plotly_chart(fig_shap_bar, key="xai_global_shap_bar")

    with col_xai_right:
        st.markdown(
            f'<div class="panel-title">Sample Attribution · {patient_id_str}</div>'
            f'<div class="panel-sub">{patient_title_str} (top 10 loci, log-odds direction)</div>',
            unsafe_allow_html=True,
        )

        pat_trans = transform_patient_features(primary_binary_model, patient_features)
        gene_names_waterfall = [bm["gene"].replace("gene_", "") for bm in top_biomarkers[:10]]

        patient_contribs: List[float] = []
        for bm in top_biomarkers[:10]:
            gene_name = bm["gene"]
            if gene_name in selected_genes:
                feat_idx = selected_genes.index(gene_name)
                contrib = float(pat_trans[0][feat_idx] * bm["raw_shap"])
            else:
                contrib = float(bm["raw_shap"])
            patient_contribs.append(contrib)

        waterfall_df = pd.DataFrame(
            {"Gene": gene_names_waterfall, "Contribution": patient_contribs}
        ).sort_values(by="Contribution", key=abs, ascending=True)
        wf_colors = [CRIMSON if v >= 0 else "#0F766E" for v in waterfall_df["Contribution"]]

        max_abs_c = max(float(waterfall_df["Contribution"].abs().max()), 1e-4)
        fig_waterfall = go.Figure(
            go.Bar(
                x=waterfall_df["Contribution"],
                y=waterfall_df["Gene"],
                orientation="h",
                width=0.62,
                marker=dict(color=wf_colors),
                text=[f" {v:+.3f}" for v in waterfall_df["Contribution"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10.5, color=INK_PRIMARY, family=FONT_MONO),
            )
        )
        apply_editorial_layout(
            fig_waterfall,
            height=300,
            margin=dict(l=8, r=64, t=6, b=24),
            xaxis=_editorial_axis("SHAP Attribution (Log-Odds)", range=[-max_abs_c * 1.48, max_abs_c * 1.48], zeroline=True),
            yaxis=_editorial_axis(tick_size=11, showgrid=False, font_family=FONT_MONO, tick_color=INK_PRIMARY),
        )
        render_plotly_chart(fig_waterfall, key="xai_patient_waterfall")

        st.markdown('<div class="panel-title" style="margin-top: 10px;">Gene Biological Context</div>', unsafe_allow_html=True)
        inspect_gene = st.selectbox(
            "Biomarker Symbol",
            [b["gene"].replace("gene_", "") for b in top_biomarkers[:15]],
            key="xai_inspect_gene",
        )
        bio_desc = GENE_BIOLOGICAL_CONTEXT.get(
            inspect_gene,
            "Epigenetic 5hmC regulatory target exhibiting differential hydroxymethylation in cfDNA plasma assays.",
        )
        st.markdown(
            f"""
            <div class="gene-callout">
                <div class="gene-callout-sym">{inspect_gene}</div>
                <div class="gene-callout-text">{bio_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown('<div class="panel-title">Ranked Biomarker Summary</div>', unsafe_allow_html=True)
    df_table = pd.DataFrame(top_biomarkers)
    df_table["Gene Symbol"] = df_table["gene"].str.replace("gene_", "", regex=False)
    df_table["Known Biological Role"] = df_table["Gene Symbol"].map(
        lambda g: GENE_BIOLOGICAL_CONTEXT.get(g, "Cellular growth and epigenetic regulator")
    )
    df_display = df_table[["rank", "Gene Symbol", "mean_shap", "direction", "Known Biological Role"]].rename(
        columns={"rank": "Rank", "mean_shap": "Mean |SHAP| Score", "direction": "Hydroxymethylation Direction"}
    )
    st.dataframe(df_display, hide_index=True, **_stretch_kwargs(st.dataframe))


# ---------------------------------------------------------
# View 3: Model Benchmarks
# ---------------------------------------------------------
def render_model_benchmarks_tab() -> None:
    """Renders cross-validated comparison bars, ROC curves, confusion matrices, and score tables."""
    st.markdown(
        '<div class="section-intro">Stratified 5-Fold Cross-Validation benchmarks across four classification pipelines for binary cancer detection and tissue-of-origin localization.</div>',
        unsafe_allow_html=True,
    )

    task_toggle = st.radio(
        "Evaluation Task",
        ["Binary Cancer Detection (Healthy vs Cancer)", "Multi-Class Tissue-of-Origin (TOO)"],
        horizontal=True,
        key="bench_task_toggle",
    )
    selected_task = "binary" if "Binary" in task_toggle else "multiclass"
    task_results = benchmark_results[selected_task]

    st.markdown('<div class="panel-title" style="margin-top: 8px;">Architecture Comparison</div>', unsafe_allow_html=True)
    if selected_task == "binary":
        metrics_to_plot = ["balanced_accuracy", "f1", "roc_auc", "mcc"]
        metric_labels = ["Balanced Accuracy", "F1 Score", "ROC-AUC", "MCC"]
    else:
        metrics_to_plot = ["balanced_accuracy", "macro_f1", "top1_accuracy", "top3_accuracy"]
        metric_labels = ["Balanced Accuracy", "Macro F1", "Top-1 Accuracy", "Top-3 Accuracy"]

    plot_data: List[Dict[str, Any]] = []
    for mk in MODEL_KEYS:
        mean_m = task_results.get(mk, {}).get("mean_metrics", {})
        for metric_key, label in zip(metrics_to_plot, metric_labels):
            val = mean_m.get(f"{metric_key}_mean", mean_m.get(metric_key, 0.0))
            plot_data.append({"Model": MODEL_DISPLAY_NAMES.get(mk, mk), "Metric": label, "Score": float(val)})

    fig_bench = px.bar(
        pd.DataFrame(plot_data),
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_sequence=[MODEL_COLORS[mk] for mk in MODEL_KEYS],
        text_auto=".3f",
    )
    fig_bench.update_traces(
        textposition="outside",
        textfont=dict(size=10, color=INK_PRIMARY, family=FONT_MONO),
        cliponaxis=False,
    )
    apply_editorial_layout(
        fig_bench,
        height=340,
        margin=dict(l=12, r=12, t=38, b=16),
        yaxis=_editorial_axis("Score", range=[0.0, 1.16]),
        xaxis=_editorial_axis(title="", tick_size=12, showgrid=False, tick_color=INK_PRIMARY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None, font=dict(color=INK_MUTED, size=11)),
    )
    render_plotly_chart(fig_bench, key=f"bench_perf_bar_{selected_task}")

    if selected_task == "binary":
        col_roc, col_cm_summary = st.columns([1.2, 1], gap="large")

        with col_roc:
            st.markdown('<div class="panel-title">Receiver Operating Characteristic</div>', unsafe_allow_html=True)
            fig_roc = go.Figure()
            for mk in MODEL_KEYS:
                raw_m = task_results[mk].get("metrics_raw", {})
                fpr = raw_m.get("fpr", np.array([0, 1]))
                tpr = raw_m.get("tpr", np.array([0, 1]))
                auc_val = raw_m.get("roc_auc", 0.5)
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"{MODEL_SHORT_NAMES[mk]} (AUC = {auc_val:.3f})",
                        line=dict(color=MODEL_COLORS.get(mk, COBALT), width=2.0),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Chance (AUC = 0.500)",
                    line=dict(color="#A8A29E", dash="dash", width=1.2),
                )
            )
            apply_editorial_layout(
                fig_roc,
                height=370,
                margin=dict(l=12, r=12, t=10, b=16),
                xaxis=_editorial_axis("False Positive Rate (1 − Specificity)", range=[-0.02, 1.02]),
                yaxis=_editorial_axis("True Positive Rate (Sensitivity)", range=[-0.02, 1.02]),
                legend=dict(
                    x=0.52,
                    y=0.06,
                    bgcolor="#FFFFFF",
                    bordercolor=GRID_HAIRLINE,
                    borderwidth=1,
                    font=dict(color=INK_PRIMARY, size=11),
                ),
            )
            render_plotly_chart(fig_roc, key="bench_roc_curves")

        with col_cm_summary:
            st.markdown('<div class="panel-title">XGBoost Confusion Matrix</div>', unsafe_allow_html=True)
            cm = confusion_matrix(y_binary, task_results["xgboost"]["predictions"])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=["Healthy", "Cancer"],
                y=["Healthy", "Cancer"],
                color_continuous_scale=EDITORIAL_HEATMAP_SCALE,
            )
            fig_cm.update_traces(xgap=3, ygap=3, textfont=dict(size=14, family=FONT_MONO))
            apply_editorial_layout(
                fig_cm,
                height=370,
                margin=dict(l=12, r=12, t=10, b=16),
                xaxis=dict(tickfont=dict(size=12, color=INK_PRIMARY), title_font=dict(size=11.5, color=INK_MUTED)),
                yaxis=dict(tickfont=dict(size=12, color=INK_PRIMARY), title_font=dict(size=11.5, color=INK_MUTED)),
                coloraxis_showscale=False,
            )
            render_plotly_chart(fig_cm, key="bench_xgb_confusion_matrix")

    else:
        st.markdown('<div class="panel-title">Tissue-of-Origin Confusion Matrices (2x2 Grid)</div>', unsafe_allow_html=True)
        sorted_tissue_classes = list(np.sort(np.unique(y_multiclass)))
        classes = decode_multiclass_labels(list(task_results["xgboost"].get("classes_", sorted_tissue_classes)), sorted_tissue_classes)

        c1, c2 = st.columns(2, gap="large")
        c3, c4 = st.columns(2, gap="large")
        cols_grid = [c1, c2, c3, c4]

        for i, mk in enumerate(MODEL_KEYS):
            with cols_grid[i]:
                st.markdown(f"**{MODEL_DISPLAY_NAMES[mk]}**")
                preds_mc = np.asarray(task_results[mk]["predictions"])
                if np.issubdtype(preds_mc.dtype, np.integer):
                    preds_mc = np.array(decode_multiclass_labels(list(preds_mc), sorted_tissue_classes))
                cm_mc = confusion_matrix(y_multiclass, preds_mc, labels=classes)

                fig_cm_g = px.imshow(
                    cm_mc,
                    text_auto=True,
                    labels=dict(x="Predicted", y="True", color="Samples"),
                    x=classes,
                    y=classes,
                    color_continuous_scale=EDITORIAL_HEATMAP_SCALE,
                )
                fig_cm_g.update_traces(xgap=2, ygap=2, textfont=dict(size=11, family=FONT_MONO))
                apply_editorial_layout(
                    fig_cm_g,
                    height=300,
                    margin=dict(l=8, r=8, t=8, b=8),
                    xaxis=dict(tickfont=dict(size=10, color=INK_MUTED)),
                    yaxis=dict(tickfont=dict(size=10, color=INK_MUTED)),
                    coloraxis_showscale=False,
                )
                render_plotly_chart(fig_cm_g, key=f"bench_mc_cm_{mk}")

    st.markdown("---")
    st.markdown('<div class="panel-title">Evaluation Summary Table</div>', unsafe_allow_html=True)
    table_rows: List[Dict[str, str]] = []
    for mk in MODEL_KEYS:
        mm = task_results[mk].get("mean_metrics", {})
        row: Dict[str, str] = {"Model Architecture": MODEL_DISPLAY_NAMES[mk]}
        if selected_task == "binary":
            row["Balanced Accuracy"] = f"{mm.get('balanced_accuracy_mean', 0.0):.4f}"
            row["F1 Score"] = f"{mm.get('f1_mean', 0.0):.4f}"
            row["ROC-AUC"] = f"{mm.get('roc_auc_mean', 0.0):.4f}"
            row["Sensitivity"] = f"{mm.get('sensitivity_mean', 0.0):.4f}"
            row["Specificity"] = f"{mm.get('specificity_mean', 0.0):.4f}"
            row["MCC"] = f"{mm.get('mcc_mean', 0.0):.4f}"
        else:
            row["Balanced Accuracy"] = f"{mm.get('balanced_accuracy_mean', 0.0):.4f}"
            row["Macro F1"] = f"{mm.get('macro_f1_mean', 0.0):.4f}"
            row["Top-1 Accuracy"] = f"{mm.get('top1_accuracy_mean', 0.0):.4f}"
            row["Top-3 Accuracy"] = f"{mm.get('top3_accuracy_mean', 0.0):.4f}"
            row["MCC"] = f"{mm.get('mcc_mean', 0.0):.4f}"
        table_rows.append(row)

    st.dataframe(pd.DataFrame(table_rows), hide_index=True, **_stretch_kwargs(st.dataframe))


# ---------------------------------------------------------
# View 4: Dataset & Cohort
# ---------------------------------------------------------
def render_dataset_cohort_tab() -> None:
    """Renders cohort summary strip, class breakdown, per-gene 5hmC boxplots, and bibliography."""
    total_samples = int(len(X_df))
    total_loci = int(X_df.shape[1])
    n_classes = int(y_multiclass.nunique())
    n_cases = int((y_binary == 1).sum())
    n_controls = int((y_binary == 0).sum())

    st.markdown(
        f"""
        <div class="stats-strip">
            <div class="stat-cell">
                <div class="stat-num">{total_samples}</div>
                <div class="stat-lbl">Plasma Samples</div>
            </div>
            <div class="stat-cell">
                <div class="stat-num">{total_loci:,}</div>
                <div class="stat-lbl">5hmC Genomic Loci</div>
            </div>
            <div class="stat-cell">
                <div class="stat-num">{n_classes}</div>
                <div class="stat-lbl">Diagnostic Entities</div>
            </div>
            <div class="stat-cell">
                <div class="stat-num">{n_cases} / {n_controls}</div>
                <div class="stat-lbl">Cases / Healthy Controls</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    class_counts = y_multiclass.value_counts().reset_index()
    class_counts.columns = ["Cancer Type", "Sample Count"]
    class_counts_sorted = class_counts.sort_values("Sample Count", ascending=True)

    col_coh_left, col_coh_right = st.columns([1, 1.35], gap="large")

    with col_coh_left:
        st.markdown(
            '<div class="panel-title">Cohort Class Composition</div>'
            '<div class="panel-sub">Sample count and cohort share per pathological group</div>',
            unsafe_allow_html=True,
        )
        comp_colors = ["#0F766E" if c == "Healthy" else COBALT for c in class_counts_sorted["Cancer Type"]]
        fig_comp = go.Figure(
            go.Bar(
                x=class_counts_sorted["Sample Count"],
                y=class_counts_sorted["Cancer Type"],
                orientation="h",
                width=0.55,
                marker=dict(color=comp_colors),
                text=[f" {cnt} ({cnt / total_samples * 100:.0f}%)" for cnt in class_counts_sorted["Sample Count"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color=INK_PRIMARY, family=FONT_MONO),
            )
        )
        max_cnt = int(class_counts_sorted["Sample Count"].max()) if len(class_counts_sorted) else 100
        apply_editorial_layout(
            fig_comp,
            height=340,
            margin=dict(l=8, r=72, t=8, b=24),
            xaxis=_editorial_axis("Sample Count", range=[0, max_cnt * 1.28]),
            yaxis=_editorial_axis(tick_size=12, showgrid=False, tick_color=INK_PRIMARY),
        )
        render_plotly_chart(fig_comp, key="dataset_cohort_bar")

    with col_coh_right:
        st.markdown(
            '<div class="panel-title">5hmC Signal Distribution by Gene</div>'
            '<div class="panel-sub">Log2-CPM hydroxymethylation distribution across diagnostic entities</div>',
            unsafe_allow_html=True,
        )
        available_gene_cols = [c for c in X_df.columns if c.startswith("gene_")][:50]
        clean_gene_names = [g.replace("gene_", "") for g in available_gene_cols]
        default_gene = "KRAS" if "KRAS" in clean_gene_names else clean_gene_names[0]

        selected_gene_symbol = st.selectbox(
            "Gene Symbol",
            clean_gene_names,
            index=clean_gene_names.index(default_gene),
            key="dataset_gene_select",
        )
        selected_col = f"gene_{selected_gene_symbol}"

        df_gene_dist = pd.DataFrame({"Cancer Type": y_multiclass, "5hmC Signal (log2 CPM)": X_df[selected_col]})
        fig_box = px.box(
            df_gene_dist,
            x="Cancer Type",
            y="5hmC Signal (log2 CPM)",
            color="Cancer Type",
            points="all",
            color_discrete_map=TISSUE_COLORS,
        )
        fig_box.update_traces(marker=dict(size=4, opacity=0.45), line=dict(width=1.4))
        apply_editorial_layout(
            fig_box,
            height=300,
            margin=dict(l=8, r=12, t=8, b=22),
            xaxis=_editorial_axis(title="", tick_size=11.5, showgrid=False, tick_color=INK_PRIMARY),
            yaxis=_editorial_axis("5hmC Level (log2 CPM)"),
            showlegend=False,
        )
        render_plotly_chart(fig_box, key="dataset_gene_boxplot")

    st.markdown(
        """
        <div class="bib-block">
            <div class="panel-title">Data Sources &amp; Scientific Literature References</div>
            <div class="bib-list">
                <strong>1. Primary Training Cohort:</strong> NCBI GEO <a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE89570" target="_blank">GSE89570</a> — Li, Zhang, et al. <em>5-Hydroxymethylcytosine signatures in circulating cell-free DNA as diagnostic biomarkers for human cancers.</em> <strong>Cell Res.</strong> 27, 1243–1257 (2017).<br>
                <strong>2. External Validation Cohort:</strong> NCBI GEO <a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81314" target="_blank">GSE81314</a> — Song et al. <em>5-Hydroxymethylcytosine signatures in cell-free DNA provide information about tumor types and stages.</em> <strong>Cell Res.</strong> 27, 1231–1242 (2017).<br>
                <strong>3. Reference Methylation Atlas:</strong> NCBI GEO <a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE233417" target="_blank">GSE233417</a> (GTEx 29 human tissue types) &amp; Moss et al. <em>Nat. Commun.</em> 9, 5068 (2018) / cfSort (2023).<br>
                <strong>4. TOO &amp; CUP Benchmarks:</strong> Conway et al. <em>CUPiD cfDNA classifier</em> (<strong>Nat. Commun.</strong> 2024) &amp; Liu et al. <em>CCGA Consortium</em> (<strong>Ann. Oncol.</strong> 2020).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Renders understated institutional footer."""
    st.markdown("---")
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; padding-bottom: 12px; color: #78716C; font-size: 0.78rem;">
            <span>cfDNA 5hmC Multi-Cancer Detection &amp; Tissue-of-Origin Workbench</span>
            <span>Department of IT · IPEC Ghaziabad</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Application Main Execution Flow
# ---------------------------------------------------------
selected_sample_idx, patient_id_str, patient_title_str, selected_profile_desc, selected_profile_meta = render_sidebar(
    X_df, sample_profiles
)
render_masthead()
active_view = render_navigation()

if active_view == "Patient Diagnosis":
    render_patient_diagnosis_tab(
        selected_sample_idx,
        patient_id_str,
        patient_title_str,
        selected_profile_desc,
        selected_profile_meta,
    )
elif active_view == "Biomarker Explorer":
    render_biomarker_explorer_tab(selected_sample_idx, patient_id_str, patient_title_str)
elif active_view == "Model Benchmarks":
    render_model_benchmarks_tab()
else:
    render_dataset_cohort_tab()

render_footer()
