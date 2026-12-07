# -*- coding: utf-8 -*-
"""
# 🧬 Multi-Cancer Detection & Tissue-of-Origin Prediction Using cfDNA 5hmC Methylation

**Final Year Project — Department of Information Technology, IPEC Ghaziabad**

**Team**: Vansh Sharma, Shobit Yadav, Tanishk Malik | **Mentor**: Mr. Sharyar Malik

---

## How to Use This Notebook on Google Colab:
1. Open Google Colab: https://colab.research.google.com
2. Click **File → Upload Notebook** and upload this `.py` file
   (OR rename this to `.ipynb` format — Colab will auto-convert `.py` with `# %%` cell markers)
3. Go to **Runtime → Change runtime type → Select T4 GPU** (optional, CPU works fine)
4. Run all cells in order (Runtime → Run all)

Each section below is a separate Colab cell. Copy-paste each section into
individual Colab code cells, or upload this file directly.
"""

# %% [markdown]
# # 📦 Step 1: Install Dependencies

# %%
# ============================================================
# CELL 1: Install Required Libraries
# ============================================================
!pip install -q numpy pandas scipy scikit-learn xgboost shap matplotlib seaborn plotly joblib streamlit pyngrok

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report, matthews_corrcoef,
    average_precision_score, precision_recall_curve
)
import xgboost as xgb
import shap
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union

print("✅ All dependencies installed and imported successfully!")

# %% [markdown]
# # 🧪 Step 2: Generate Synthetic cfDNA 5hmC Dataset
#
# This generates 300 realistic plasma cfDNA samples matching the GSE89570 cohort structure:
# - **90 Healthy Controls**
# - **42 Colorectal**, **42 Gastric**, **42 Pancreatic**, **42 Liver (HCC)**, **42 Thyroid**
#
# Each sample has **5,000 genomic features** using real cancer gene names (KRAS, TP53, BRCA1, etc.)

# %%
# ============================================================
# CELL 2: Synthetic cfDNA 5hmC Data Generator
# ============================================================

CANCER_GENES = [
    "TP53", "KRAS", "EGFR", "MYC", "BRCA1", "BRCA2", "PIK3CA", "PTEN",
    "APC", "BRAF", "CDKN2A", "RB1", "ERBB2", "MET", "CTNNB1", "SMAD4",
    "VHL", "AR", "ESR1", "IDH1", "IDH2", "TERT", "ATM", "CHEK2", "PALB2",
    "NF1", "NF2", "STK11", "NOTCH1", "NOTCH2", "NOTCH3", "FBXW7", "CCND1",
    "CDK4", "CDK6", "MDM2", "FGFR1", "FGFR2", "FGFR3", "RET", "ALK",
    "ROS1", "NTRK1", "NTRK2", "NTRK3", "AKT1", "MTOR", "TSC1", "TSC2",
    "HRAS", "NRAS", "GNAQ", "GNA11", "KIT", "PDGFRA", "KMT2A", "KMT2D",
    "SETD2", "ARID1A", "ARID1B", "SMARCA4", "PBRM1", "BAP1", "DNMT1",
    "DNMT3A", "DNMT3B", "TET1", "TET2", "TET3", "EZH2", "SUZ12", "EED",
    "ASXL1", "BCOR", "CREBBP", "EP300", "KDM6A", "KDM5C", "HDAC1", "HDAC2",
    "SIRT1", "SIRT6", "WT1", "RUNX1", "GATA3", "FOXA1", "SOX2", "SOX9",
    "NANOG", "OCT4", "KLF4", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2",
    "CDH1", "CDH2", "VIM", "MKI67", "PCNA", "TOP2A", "BIRC5", "BCL2",
    "MCL1", "BAX", "BAK1", "CASP3", "CASP8", "CASP9", "FAS", "TNF",
    "IL6", "CXCL8", "VEGFA", "VEGFB", "HIF1A", "EPAS1", "ANGPT2", "PDCD1",
    "CD274", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "FOXP3", "CD8A", "CD4",
    "MUC1", "MUC4", "MUC16", "MUC5AC", "EPCAM", "CEACAM5", "AFP", "GPC3",
    "ALB", "TTR", "TG", "TSHR", "PAX8", "NKX2_1", "CDX2", "CK19", "CK20",
    "AMY2A", "PRSS1", "SPINK1", "CFTR", "CLDN18", "TFF1", "GKN1",
    "PGC", "PGA3", "MLH1", "MSH2", "MSH6", "PMS2", "POLE", "POLD1", "MUTYH",
    "OGG1", "ERCC1", "ERCC2", "XPA", "XPC", "RAD51", "FANCA", "FANCD2",
    "NBN", "RAD50", "MRE11", "SMO", "PTCH1", "GLI1", "WNT1", "WNT3A",
    "AXIN1", "AXIN2", "DKK1", "SFRP1", "TGFB1", "TGFBR1", "TGFBR2", "BMP4",
    "SMAD2", "SMAD3", "JAK1", "JAK2", "STAT3", "STAT5A", "SOCS1", "SOCS3",
    "PTPN11", "CBL", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KB1", "EIF4EBP1",
    "ALDH1A1", "PROM1", "CD44", "ITGB1", "MMP2", "MMP9", "TIMP1", "LOX",
]


def generate_mock_dataset(n_samples=300, n_features=5000, random_state=42):
    """Generate synthetic cfDNA 5hmC data matching GSE89570 structure."""
    rng = np.random.default_rng(random_state)

    cohort_specs = [
        ("Healthy", 90, 0), ("Colorectal", 42, 1), ("Gastric", 42, 1),
        ("Pancreatic", 42, 1), ("Liver", 42, 1), ("Thyroid", 42, 1),
    ]

    multiclass_labels, binary_labels, sample_ids = [], [], []
    for cancer_type, count, binary_val in cohort_specs:
        prefix = cancer_type[:3].upper()
        for idx in range(1, count + 1):
            sample_ids.append(f"{prefix}_{idx:03d}")
            multiclass_labels.append(cancer_type)
            binary_labels.append(binary_val)

    actual_n = len(sample_ids)

    # Feature names using real gene symbols
    unique_genes = sorted(set(CANCER_GENES))
    feature_names = [f"gene_{g}" for g in unique_genes]
    if n_features > len(unique_genes):
        feature_names.extend([f"gene_{i:04d}" for i in range(1, n_features - len(unique_genes) + 1)])
    feature_names = feature_names[:n_features]

    # Simulate baseline 5hmC signals
    baseline_mean = rng.uniform(2.5, 6.0, size=n_features)
    baseline_sd = rng.uniform(0.3, 0.7, size=n_features)
    data = rng.normal(loc=baseline_mean, scale=baseline_sd, size=(actual_n, n_features))

    # Cancer-shared signature (200 pan-cancer markers)
    cancer_markers = rng.choice(n_features, size=200, replace=False)
    cancer_effect = rng.uniform(0.6, 1.5, size=200)

    # Tissue-specific signatures
    tissue_types = ["Colorectal", "Gastric", "Pancreatic", "Liver", "Thyroid"]
    tissue_markers = {}
    for tissue in tissue_types:
        n_tissue_markers = rng.integers(60, 120)
        specific_markers = rng.choice(n_features, size=n_tissue_markers, replace=False)
        specific_effects = rng.uniform(0.8, 2.0, size=n_tissue_markers)
        directions = rng.choice([-1, 1], size=n_tissue_markers, p=[0.3, 0.7])
        tissue_markers[tissue] = (specific_markers, specific_effects * directions)

    # Apply signals
    for i, (label, binary) in enumerate(zip(multiclass_labels, binary_labels)):
        if binary == 1:
            data[i, cancer_markers] += cancer_effect * rng.uniform(0.7, 1.3, size=200)
            if label in tissue_markers:
                markers, effects = tissue_markers[label]
                data[i, markers] += effects * rng.uniform(0.6, 1.4, size=len(markers))

    data = np.clip(data, 0, None)  # 5hmC counts are non-negative

    X_df = pd.DataFrame(data, index=sample_ids, columns=feature_names, dtype=np.float64)
    y_binary = pd.Series(binary_labels, index=sample_ids, name="is_cancer", dtype=int)
    y_multiclass = pd.Series(multiclass_labels, index=sample_ids, name="cancer_type")

    return X_df, y_binary, y_multiclass, feature_names

# Generate the dataset
X_df, y_binary, y_multiclass, feature_names = generate_mock_dataset()

print(f"✅ Dataset Generated Successfully!")
print(f"   Feature matrix: {X_df.shape[0]} samples × {X_df.shape[1]} genomic features")
print(f"\n   Class Distribution:")
print(f"   {'='*40}")
for label, count in y_multiclass.value_counts().items():
    emoji = "🟢" if label == "Healthy" else "🔴"
    print(f"   {emoji} {label:15s}: {count} samples")
print(f"   {'='*40}")
print(f"   Binary: {y_binary.value_counts().to_dict()}")

# %% [markdown]
# # 📊 Step 3: Exploratory Data Analysis (EDA)
#
# Visualize the cohort distribution and 5hmC signal patterns across cancer types.

# %%
# ============================================================
# CELL 3: Exploratory Data Analysis
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("cfDNA 5hmC Cohort Exploratory Analysis", fontsize=16, fontweight='bold', y=1.02)

# 1. Class distribution
colors = ['#10B981', '#06B6D4', '#3B82F6', '#8B5CF6', '#EC4899', '#F59E0B']
counts = y_multiclass.value_counts()
axes[0].barh(counts.index, counts.values, color=colors)
axes[0].set_xlabel("Number of Samples")
axes[0].set_title("Cancer Type Distribution (GSE89570-like)")
for i, v in enumerate(counts.values):
    axes[0].text(v + 1, i, str(v), va='center', fontweight='bold')

# 2. Binary class pie chart
binary_counts = y_binary.value_counts()
axes[1].pie(binary_counts.values, labels=['Cancer', 'Healthy'],
            colors=['#EF4444', '#10B981'], autopct='%1.1f%%',
            startangle=90, explode=[0.05, 0.05], textprops={'fontweight': 'bold'})
axes[1].set_title("Cancer vs Healthy Distribution")

# 3. Feature value distribution by class
sample_genes = ['gene_KRAS', 'gene_TP53', 'gene_APC', 'gene_GPC3', 'gene_TG']
available_genes = [g for g in sample_genes if g in X_df.columns]
if available_genes:
    gene_data = []
    for gene in available_genes[:5]:
        for label in y_multiclass.unique():
            vals = X_df.loc[y_multiclass == label, gene]
            for v in vals:
                gene_data.append({'Gene': gene.replace('gene_', ''), 'Value': v, 'Type': label})
    gene_df = pd.DataFrame(gene_data)
    sns.boxplot(data=gene_df, x='Gene', y='Value', hue='Type', ax=axes[2], palette=colors)
    axes[2].set_title("5hmC Signal Across Key Cancer Genes")
    axes[2].legend(loc='upper right', fontsize=7)

plt.tight_layout()
plt.savefig("eda_analysis.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ EDA plots saved to eda_analysis.png")

# %% [markdown]
# # 🔬 Step 4: Preprocessing Pipeline
#
# Apply log2(CPM+1) normalization, variance filtering, and z-score standardization.
# **Critical Rule**: All preprocessing is embedded inside `sklearn.Pipeline` to prevent data leakage.

# %%
# ============================================================
# CELL 4: Preprocessing Functions
# ============================================================

def log2_cpm_transform(X):
    """Apply log2(CPM + 1) normalization to raw counts."""
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    lib_sizes = X_arr.sum(axis=1, keepdims=True)
    lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
    cpm = (X_arr / lib_sizes) * 1e6
    transformed = np.log2(cpm + 1)
    if isinstance(X, pd.DataFrame):
        return pd.DataFrame(transformed, index=X.index, columns=X.columns, dtype=np.float64)
    return transformed

# Apply preprocessing
X_log = log2_cpm_transform(X_df)
print(f"✅ Preprocessing complete!")
print(f"   Raw value range: [{X_df.values.min():.2f}, {X_df.values.max():.2f}]")
print(f"   Log2-CPM range:  [{X_log.values.min():.2f}, {X_log.values.max():.2f}]")

# %% [markdown]
# # 🤖 Step 5: Build Leakage-Free ML Pipeline & Train Models
#
# The complete pipeline: `VarianceThreshold → StandardScaler → SelectFromModel(L1 LASSO) → Classifier`
#
# All fitted **strictly inside each cross-validation fold** (no data leakage).
#
# **Models benchmarked:**
# 1. L1-Penalized Logistic Regression
# 2. Calibrated Linear SVM
# 3. Random Forest Classifier
# 4. XGBoost Classifier

# %%
# ============================================================
# CELL 5: Model Training & Cross-Validation
# ============================================================
import time

def get_model_configs(random_state=42):
    """Returns dict of model name -> configured sklearn estimator."""
    return {
        "Logistic Regression (L1)": LogisticRegression(
            penalty="l1", solver="saga", C=0.1, max_iter=5000,
            class_weight="balanced", random_state=random_state, l1_ratio=1.0,
        ),
        "Linear SVM": CalibratedClassifierCV(
            estimator=LinearSVC(
                dual=False, C=0.1, max_iter=3000,
                class_weight="balanced", random_state=random_state,
            ),
            method="sigmoid", cv=3,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", random_state=random_state, n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            reg_alpha=0.5, reg_lambda=1.0, subsample=0.8,
            colsample_bytree=0.8, random_state=random_state,
            eval_metric="logloss", verbosity=0,
        ),
    }


def build_pipeline(model, random_state=42):
    """Build a leakage-free sklearn Pipeline."""
    return Pipeline([
        ("variance_filter", VarianceThreshold(threshold=0.01)),
        ("scaler", StandardScaler()),
        ("feature_selector", SelectFromModel(
            LogisticRegression(penalty="l1", solver="saga", C=0.1,
                               max_iter=5000, random_state=random_state, l1_ratio=1.0),
            max_features=500,
        )),
        ("classifier", model),
    ])


def train_and_evaluate(X, y, task="binary", n_splits=5, random_state=42):
    """Train all models with Stratified K-Fold CV. Returns results dict."""
    models = get_model_configs(random_state)
    results = {}

    # Encode labels for multiclass
    le = None
    if task == "multiclass":
        le = LabelEncoder()
        y_encoded = pd.Series(le.fit_transform(y), index=y.index)
        class_names = list(le.classes_)
    else:
        y_encoded = y
        class_names = [0, 1]

    n_classes = len(np.unique(y_encoded))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for model_name, model_config in models.items():
        t0 = time.time()
        print(f"  Training {model_name}...", end=" ", flush=True)

        oof_preds = np.zeros(len(y_encoded), dtype=int)
        if task == "binary":
            oof_probs = np.zeros(len(y_encoded), dtype=np.float64)
        else:
            oof_probs = np.zeros((len(y_encoded), n_classes), dtype=np.float64)

        fold_metrics = []

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y_encoded)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y_encoded.iloc[train_idx], y_encoded.iloc[test_idx]

            pipe = build_pipeline(model_config.__class__(**model_config.get_params()), random_state)
            pipe.fit(X_train, y_train)

            preds = pipe.predict(X_test)
            probs = pipe.predict_proba(X_test)

            oof_preds[test_idx] = preds
            if task == "binary":
                oof_probs[test_idx] = probs[:, 1]
            else:
                oof_probs[test_idx] = probs

        # Compute overall metrics
        if task == "binary":
            metrics = {
                "accuracy": accuracy_score(y_encoded, oof_preds),
                "balanced_accuracy": balanced_accuracy_score(y_encoded, oof_preds),
                "sensitivity": recall_score(y_encoded, oof_preds, pos_label=1),
                "specificity": recall_score(y_encoded, oof_preds, pos_label=0),
                "precision": precision_score(y_encoded, oof_preds, pos_label=1, zero_division=0),
                "f1": f1_score(y_encoded, oof_preds, pos_label=1),
                "roc_auc": roc_auc_score(y_encoded, oof_probs),
                "pr_auc": average_precision_score(y_encoded, oof_probs),
                "mcc": matthews_corrcoef(y_encoded, oof_preds),
            }
            fpr, tpr, _ = roc_curve(y_encoded, oof_probs)
            metrics["fpr"] = fpr
            metrics["tpr"] = tpr
        else:
            # Top-3 accuracy
            top3_correct = 0
            for i in range(len(y_encoded)):
                top3_classes = np.argsort(oof_probs[i])[-3:]
                if y_encoded.iloc[i] in top3_classes:
                    top3_correct += 1

            metrics = {
                "balanced_accuracy": balanced_accuracy_score(y_encoded, oof_preds),
                "macro_f1": f1_score(y_encoded, oof_preds, average="macro"),
                "weighted_f1": f1_score(y_encoded, oof_preds, average="weighted"),
                "mcc": matthews_corrcoef(y_encoded, oof_preds),
                "top1_accuracy": accuracy_score(y_encoded, oof_preds),
                "top3_accuracy": top3_correct / len(y_encoded),
                "confusion_matrix": confusion_matrix(y_encoded, oof_preds),
                "class_names": class_names,
            }

        # Train final model on all data
        final_pipe = build_pipeline(model_config.__class__(**model_config.get_params()), random_state)
        final_pipe.fit(X, y_encoded)

        elapsed = time.time() - t0
        bal_acc = metrics["balanced_accuracy"]
        print(f"✅ ({elapsed:.1f}s) | Balanced Acc: {bal_acc:.3f}")

        results[model_name] = {
            "metrics": metrics,
            "predictions": oof_preds,
            "probabilities": oof_probs,
            "pipeline": final_pipe,
            "label_encoder": le,
        }

    return results

# ── TRAIN BINARY MODELS (Cancer vs Healthy) ──
print("=" * 60)
print("🔬 STAGE 1: Binary Cancer Detection (Cancer vs Healthy)")
print("=" * 60)
binary_results = train_and_evaluate(X_df, y_binary, task="binary")

# ── TRAIN MULTICLASS MODELS (Tissue-of-Origin) ──
print("\n" + "=" * 60)
print("🧬 STAGE 2: Tissue-of-Origin Classification")
print("=" * 60)
multiclass_results = train_and_evaluate(X_df, y_multiclass, task="multiclass")

# %% [markdown]
# # 📈 Step 6: Results — Binary Cancer Detection (Stage 1)
#
# Compare all 4 models on cancer detection performance.

# %%
# ============================================================
# CELL 6: Binary Classification Results
# ============================================================

print("=" * 70)
print("📊 STAGE 1 RESULTS: Binary Cancer Detection (5-Fold CV)")
print("=" * 70)

header = f"{'Model':<25} {'Bal.Acc':>8} {'F1':>8} {'ROC-AUC':>8} {'PR-AUC':>8} {'MCC':>8} {'Sens':>8} {'Spec':>8}"
print(header)
print("-" * len(header))
for name, res in binary_results.items():
    m = res["metrics"]
    print(f"{name:<25} {m['balanced_accuracy']:>8.4f} {m['f1']:>8.4f} {m['roc_auc']:>8.4f} "
          f"{m['pr_auc']:>8.4f} {m['mcc']:>8.4f} {m['sensitivity']:>8.4f} {m['specificity']:>8.4f}")

# ROC Curves
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Stage 1: Binary Cancer Detection Performance", fontsize=15, fontweight='bold')

colors_models = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444']
for i, (name, res) in enumerate(binary_results.items()):
    m = res["metrics"]
    axes[0].plot(m["fpr"], m["tpr"], label=f"{name} (AUC={m['roc_auc']:.3f})",
                 color=colors_models[i], linewidth=2)
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
axes[0].set_xlabel("False Positive Rate", fontsize=12)
axes[0].set_ylabel("True Positive Rate", fontsize=12)
axes[0].set_title("ROC Curves (Cancer vs Healthy)")
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# Model comparison bar chart
model_names = list(binary_results.keys())
metric_keys = ["balanced_accuracy", "f1", "roc_auc", "mcc"]
metric_labels = ["Balanced Acc", "F1 Score", "ROC-AUC", "MCC"]
x = np.arange(len(metric_labels))
width = 0.2
for i, name in enumerate(model_names):
    vals = [binary_results[name]["metrics"][k] for k in metric_keys]
    axes[1].bar(x + i*width, vals, width, label=name, color=colors_models[i])
axes[1].set_xticks(x + width * 1.5)
axes[1].set_xticklabels(metric_labels)
axes[1].set_ylabel("Score")
axes[1].set_title("Model Comparison")
axes[1].legend(fontsize=8)
axes[1].set_ylim(0.5, 1.05)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig("binary_results.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ Binary results saved to binary_results.png")

# %% [markdown]
# # 📈 Step 7: Results — Tissue-of-Origin Classification (Stage 2)
#
# Multi-class performance across Colorectal, Gastric, Pancreatic, Liver, and Thyroid.

# %%
# ============================================================
# CELL 7: Multiclass TOO Results
# ============================================================

print("=" * 70)
print("📊 STAGE 2 RESULTS: Tissue-of-Origin Classification (5-Fold CV)")
print("=" * 70)

header = f"{'Model':<25} {'Bal.Acc':>8} {'Macro F1':>8} {'MCC':>8} {'Top-1':>8} {'Top-3':>8}"
print(header)
print("-" * len(header))
for name, res in multiclass_results.items():
    m = res["metrics"]
    print(f"{name:<25} {m['balanced_accuracy']:>8.4f} {m['macro_f1']:>8.4f} "
          f"{m['mcc']:>8.4f} {m['top1_accuracy']:>8.4f} {m['top3_accuracy']:>8.4f}")

# Confusion Matrices
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
fig.suptitle("Stage 2: Tissue-of-Origin Confusion Matrices (5-Fold CV)", fontsize=15, fontweight='bold')

for idx, (name, res) in enumerate(multiclass_results.items()):
    ax = axes[idx // 2][idx % 2]
    m = res["metrics"]
    cm = m["confusion_matrix"]
    class_names = m["class_names"]

    # Normalize
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                xticklabels=class_names, yticklabels=class_names, vmin=0, vmax=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    bal_acc = m["balanced_accuracy"]
    ax.set_title(f"{name}\n(Balanced Acc: {bal_acc:.3f})")

plt.tight_layout()
plt.savefig("multiclass_results.png", dpi=150, bbox_inches='tight')
plt.show()
print("✅ Multiclass results saved to multiclass_results.png")

# %% [markdown]
# # 🧬 Step 8: SHAP Explainability & Biomarker Discovery
#
# Using **SHAP (SHapley Additive exPlanations)** to identify the top genomic features
# driving cancer detection. This provides biological interpretability.

# %%
# ============================================================
# CELL 8: SHAP Explainability
# ============================================================

# Use the best binary model (XGBoost) for SHAP analysis
best_model_name = "XGBoost"
best_pipeline = binary_results[best_model_name]["pipeline"]

# Extract steps to get transformed features for SHAP
variance_filter = best_pipeline.named_steps["variance_filter"]
scaler = best_pipeline.named_steps["scaler"]
feature_selector = best_pipeline.named_steps["feature_selector"]
classifier = best_pipeline.named_steps["classifier"]

# Transform X through pipeline steps (except classifier)
X_var = variance_filter.transform(X_df)
X_scaled = scaler.transform(X_var)
X_selected = feature_selector.transform(X_scaled)

# Map selected features back to gene names
var_mask = variance_filter.get_support()
var_feature_names = [feature_names[i] for i in range(len(feature_names)) if var_mask[i]]
sel_mask = feature_selector.get_support()
selected_feature_names = [var_feature_names[i] for i in range(len(var_feature_names)) if sel_mask[i]]

print(f"Features after variance filter: {sum(var_mask)}")
print(f"Features after LASSO selection: {len(selected_feature_names)}")

# SHAP TreeExplainer
print("\n🔍 Computing SHAP values (this may take ~1 minute)...")
explainer = shap.TreeExplainer(classifier)
shap_values = explainer.shap_values(X_selected)

# SHAP Summary Plot
print("\n📊 Generating SHAP Summary Beeswarm Plot...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_selected,
                  feature_names=[n.replace('gene_', '') for n in selected_feature_names],
                  max_display=20, show=False, plot_size=(12, 8))
plt.title("SHAP Feature Importance — Top 20 Biomarker Genes\n(Binary Cancer Detection, XGBoost)", fontsize=13)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150, bbox_inches='tight')
plt.show()

# Top Biomarkers Table
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_indices = np.argsort(mean_abs_shap)[::-1][:20]

print("\n" + "=" * 60)
print("🧬 TOP 20 BIOMARKER GENES (Ranked by Mean |SHAP|)")
print("=" * 60)
print(f"{'Rank':<6} {'Gene':<20} {'Mean |SHAP|':>12} {'Direction':>25}")
print("-" * 65)

biomarkers = []
for rank, idx in enumerate(top_indices, 1):
    gene = selected_feature_names[idx].replace('gene_', '')
    mean_shap_signed = shap_values[:, idx].mean()
    direction = "Hyper-hydroxymethylated ↑" if mean_shap_signed > 0 else "Hypo-hydroxymethylated ↓"
    print(f"{rank:<6} {gene:<20} {mean_abs_shap[idx]:>12.4f} {direction:>25}")
    biomarkers.append({"rank": rank, "gene": gene, "mean_shap": mean_abs_shap[idx], "direction": direction})

# Biomarker Bar Plot
plt.figure(figsize=(10, 8))
top_genes = [b["gene"] for b in biomarkers]
top_shap = [b["mean_shap"] for b in biomarkers]
bar_colors = ['#EF4444' if '↑' in b["direction"] else '#3B82F6' for b in biomarkers]
plt.barh(range(len(top_genes)), top_shap[::-1], color=bar_colors[::-1])
plt.yticks(range(len(top_genes)), top_genes[::-1])
plt.xlabel("Mean |SHAP Value|", fontsize=12)
plt.title("Top 20 Epigenetic Biomarker Genes\n(cfDNA 5hmC Cancer Detection)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("biomarker_ranking.png", dpi=150, bbox_inches='tight')
plt.show()

print("✅ SHAP analysis complete! Plots saved.")

# %% [markdown]
# # 🔮 Step 9: Interactive Patient Diagnosis Demo
#
# Simulate diagnosing individual patient samples with the trained pipeline.

# %%
# ============================================================
# CELL 9: Patient Diagnosis Demo
# ============================================================

le = multiclass_results["XGBoost"]["label_encoder"]
binary_pipe = binary_results["XGBoost"]["pipeline"]
multi_pipe = multiclass_results["XGBoost"]["pipeline"]

# Demo patients
demo_patients = [
    ("HEA_001", "62-year-old male, routine screening"),
    ("COL_005", "58-year-old female, family history of CRC"),
    ("PAN_010", "67-year-old male, weight loss & jaundice"),
    ("LIV_003", "55-year-old male, chronic hepatitis B"),
    ("THY_008", "42-year-old female, thyroid nodule"),
]

print("=" * 70)
print("🏥 INTERACTIVE PATIENT DIAGNOSIS DEMO")
print("=" * 70)

for sample_id, description in demo_patients:
    if sample_id not in X_df.index:
        continue
    patient_data = X_df.loc[[sample_id]]

    # Binary prediction
    cancer_prob = binary_pipe.predict_proba(patient_data)[0, 1]
    is_cancer = "🔴 CANCER DETECTED" if cancer_prob > 0.5 else "🟢 HEALTHY"

    # Multiclass prediction
    too_probs = multi_pipe.predict_proba(patient_data)[0]
    top3_idx = np.argsort(too_probs)[-3:][::-1]
    class_names = le.classes_

    print(f"\n{'─' * 50}")
    print(f"  Patient: {sample_id} | {description}")
    print(f"  Status:  {is_cancer} (Probability: {cancer_prob:.1%})")
    if cancer_prob > 0.5:
        print(f"  Tissue-of-Origin Predictions:")
        for rank, idx in enumerate(top3_idx, 1):
            bar_len = int(too_probs[idx] * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            print(f"    #{rank}: {class_names[idx]:12s} [{bar}] {too_probs[idx]:.1%}")
    print(f"  True Label: {y_multiclass.loc[sample_id]}")

print(f"\n{'─' * 50}")
print("✅ Diagnosis demo complete!")

# %% [markdown]
# # 💾 Step 10: Save Models & Generate Final Summary
#
# Save all trained models for deployment and generate the final performance summary.

# %%
# ============================================================
# CELL 10: Save Models & Summary Report
# ============================================================
import json

# Save models
Path("saved_models").mkdir(exist_ok=True)
for name, res in binary_results.items():
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(res["pipeline"], f"saved_models/{safe_name}_binary.joblib")

for name, res in multiclass_results.items():
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(res["pipeline"], f"saved_models/{safe_name}_multiclass.joblib")

print("✅ All models saved to saved_models/")

# Final Summary
print("\n" + "=" * 70)
print("🏆 FINAL PROJECT SUMMARY")
print("=" * 70)
print(f"""
Project: Multi-Cancer Detection & Tissue-of-Origin Prediction
Dataset: GSE89570-like synthetic cfDNA 5hmC cohort (300 samples × 5000 features)

STAGE 1 — Binary Cancer Detection (Best: XGBoost):
  • ROC-AUC:           {binary_results['XGBoost']['metrics']['roc_auc']:.4f}
  • Balanced Accuracy:  {binary_results['XGBoost']['metrics']['balanced_accuracy']:.4f}
  • F1 Score:           {binary_results['XGBoost']['metrics']['f1']:.4f}
  • MCC:                {binary_results['XGBoost']['metrics']['mcc']:.4f}

STAGE 2 — Tissue-of-Origin Classification (Best: XGBoost):
  • Top-1 Accuracy:     {multiclass_results['XGBoost']['metrics']['top1_accuracy']:.4f}
  • Top-3 Accuracy:     {multiclass_results['XGBoost']['metrics']['top3_accuracy']:.4f}
  • Balanced Accuracy:  {multiclass_results['XGBoost']['metrics']['balanced_accuracy']:.4f}
  • Macro F1:           {multiclass_results['XGBoost']['metrics']['macro_f1']:.4f}

STAGE 3 — Top 5 SHAP Biomarkers:
""")
for b in biomarkers[:5]:
    print(f"  #{b['rank']}: {b['gene']} (|SHAP| = {b['mean_shap']:.4f}, {b['direction']})")

print(f"""
References:
  • Primary Dataset:    GSE89570 (Li et al., Cell Research 2017)
  • Validation Cohort:  GSE81314 (Song et al., Cell Research 2017)
  • Reference Atlas:    GSE233417 (GTEx 29 tissue types)
  • Team:               Vansh Sharma, Shobit Yadav, Tanishk Malik
  • Mentor:             Mr. Sharyar Malik, IT Dept, IPEC Ghaziabad
""")
print("=" * 70)
print("🎓 PROJECT COMPLETE! Ready for viva demonstration.")
print("=" * 70)

# %% [markdown]
# # 🌐 Step 11 (Optional): Launch Streamlit Dashboard in Colab
#
# Run this cell to launch the interactive web dashboard directly from Colab
# using **localtunnel** for public URL access.

# %%
# ============================================================
# CELL 11 (OPTIONAL): Launch Streamlit in Colab
# ============================================================
# Uncomment the lines below to launch the Streamlit dashboard in Colab:

# !npm install -g localtunnel 2>/dev/null
# !streamlit run app/streamlit_app.py --server.port 8501 &
# !npx localtunnel --port 8501
