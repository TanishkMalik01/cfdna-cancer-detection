# Multi-Cancer Early Detection & Tissue-of-Origin Prediction via cfDNA 5hmC Methylation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.43+-purple.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end clinical machine learning framework and interactive decision-support system for non-invasive, multi-cancer liquid biopsy detection. Leveraging genome-wide 5-hydroxymethylcytosine (5hmC) sequencing of cell-free circulating DNA (cfDNA), this pipeline achieves high-precision binary cancer screening and multiclass tissue-of-origin (TOO) discrimination across five high-incidence malignancies (Colorectal, Gastric, Pancreatic, Hepatocellular, and Thyroid cancers), supported by SHAP-driven explainable AI (XAI) biomarker attribution.

---

## 🔬 Scientific Background & Abstract

Circulating cell-free DNA (cfDNA) 5-hydroxymethylcytosine (5hmC) modifications represent an epigenetic biomarker capable of detecting early neoplastic transitions. Unlike 5mC bisulfite sequencing which inflicts severe DNA degradation, 5hmC sequencing retains high genomic library integrity from low-yield blood plasma samples (~5–10 ng cfDNA). 

This project implements a clinical bioinformatics and machine learning pipeline trained and evaluated on blood plasma cfDNA profiles derived from NCBI GEO (GSE89570; *Li et al., Cell Research 2017*). Through counts-per-million (CPM) log2 normalization, low-variance genomic filtering, L1-regularized LASSO biomarker selection, and cross-validated ensemble models (XGBoost, Random Forest, Calibrated SVM, L1-Logistic Regression), the platform provides:
1. **Binary Detection**: Discriminating malignant cancer states from healthy control profiles with high sensitivity and specificity.
2. **Tissue-of-Origin (TOO) Classification**: Accurately mapping primary anatomical site of origin across colorectal, gastric, pancreatic, liver, and thyroid malignancies.
3. **Model Interpretability (XAI)**: Global and local SHAP explanations uncovering clinically meaningful epigenetic cancer genes (*KRAS, TP53, APC, SMAD4, GPC3, TG, MUC16*).

---

## 🏛️ Pipeline Architecture

```
                                [ Blood Plasma cfDNA ]
                                          │
                                          ▼
                         [ 5hmC Sequencing Profiling ]
                                (GSE89570 / Mock)
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          Bioinformatics Preprocessing                            │
│  • Library Size Normalization (log2 CPM)                                       │
│  • Near-Zero Variance Genomic Feature Filtering                                 │
│  • Z-Score Standardization                                                      │
└─────────────────────────────────────┬───────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      Biomarker Selection & ML Classifiers                       │
│  • SelectFromModel (L1-Penalized Sparse Regularization)                         │
│  • Stratified 5-Fold Cross Validation                                           │
│  • Models: XGBoost, Random Forest, Calibrated SVM, Sparse Logistic Regression   │
└─────────────────────────────────────┬───────────────────────────────────────────┘
                                      │
            ┌─────────────────────────┴─────────────────────────┐
            ▼                                                   ▼
┌───────────────────────────────┐                   ┌───────────────────────────────┐
│    Binary Cancer Screening    │                   │   Tissue-of-Origin (TOO)      │
│   (Healthy vs. Pan-Cancer)    │                   │   (CRC, GAST, PANC, LIV, THY) │
└───────────────┬───────────────┘                   └───────────────┬───────────────┘
                │                                                   │
                └─────────────────────────┬─────────────────────────┘
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     Explainability & Decision Support UI                        │
│  • SHAP Beeswarm & Waterfall Patient-Level Attribution Breakdown                │
│  • Interactive Streamlit Dashboard (Dark Mode / Glassmorphism)                  │
│  • Top-3 TOO Confidence Margins & Differential Gene Distributions               │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Prerequisites & Environment Setup
Clone the repository and install dependencies in Python 3.10+:

```bash
git clone https://github.com/your-username/cfdna_cancer_detection.git
cd cfdna_cancer_detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset (Offline Mode)
To synthesize 300 realistic plasma cfDNA 5hmC sample profiles:
```bash
python3 src/generate_mock_data.py
```

### 3. Train & Benchmark All Models
Run cross-validation benchmarks and serialize trained pipelines:
```bash
python3 src/models.py
```
Models will be saved in `saved_models/` (`.joblib` format).

### 4. Launch the Interactive Dashboard
Launch the Streamlit web application:
```bash
streamlit run app/streamlit_app.py
```
Open your browser at `http://localhost:8501`.

---

## 📊 Dashboard Modules

| Tab | Feature | Description |
|---|---|---|
| **🔬 Patient Diagnosis** | Interactive Liquid Biopsy Triage | Real-time cancer probability gauge, Top-3 predicted tissue sites, and confidence margins for individual patient samples. |
| **🧬 Biomarker Explorer** | Explainable AI (SHAP) | Beeswarm global impact distributions, waterfall plots for patient-specific attributions, and oncological gene context cards. |
| **📊 Model Benchmarks** | Comparative Evaluation | Overlaid ROC curves, Confusion Matrices (2x2 grid), Balanced Accuracy, F1, and MCC scores across all 4 machine learning models. |
| **📋 Dataset & Cohort** | Cohort Profiling | Class distribution breakdowns, 5hmC gene modification violin/box distributions, and GSE89570 cohort statistics. |

---

## 📁 Repository Structure

```
cfdna_cancer_detection/
├── app/
│   ├── assets/
│   │   └── style.css            # Custom glassmorphism & cyber-genomics CSS
│   ├── sample_profiles.json     # 10 pre-configured patient profiles for live viva demos
│   └── streamlit_app.py         # Main multi-tab interactive Streamlit dashboard
├── data/
│   ├── mock/                    # Synthetic cfDNA counts, labels, and clinical metadata
│   └── raw/                     # GEO series matrices (GSE89570)
├── saved_models/
│   └── .gitkeep                 # Trained joblib model artifacts
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Unified data loader (GEO + Synthetic fallbacks)
│   ├── download_data.py         # GEO automated downloader
│   ├── evaluate.py              # Statistical metrics, ROC/PR curves, confusion matrices
│   ├── explainability.py        # SHAP Tree/Kernel explainers, waterfall & beeswarm plots
│   ├── feature_selection.py     # LASSO & Mutual Information feature selectors
│   ├── generate_mock_data.py    # Realistic synthetic cfDNA 5hmC count generator
│   ├── models.py                # Pipeline architecture & cross-validation training
│   └── preprocessing.py         # CPM normalization, variance filtering & scaling
├── requirements.txt
└── README.md
```

---

---

## 📚 Literature References & Primary Datasets (From Review Paper)

This implementation directly operationalizes the datasets, benchmark models, and clinical validation protocols synthesized in our review paper (*Sharma, Yadav, Malik & Malik, 2025*):

### Primary & Validation Cohorts
| Accession | Cohort & Study | Assay Platform | Role in Project Pipeline |
|---|---|---|---|
| **[GSE89570](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE89570)** | Li, Zhang et al. (*Cell Res* 2017) | 5hmC-Seal (plasma cfDNA + tissue gDNA) | **Primary Training & Testing Series** (~604 samples: 90 healthy, 260 cancer across Colorectal, Gastric, Pancreatic, Liver, Thyroid, 71 benign). Metadata filtering strictly isolates circulating plasma cfDNA and eliminates solid tissue gDNA. |
| **[GSE81314](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81314)** | Song et al. (*Cell Res* 2017) | 5hmC-Seal Shotgun Sequencing | **Independent External Validation Cohort** (79 sequenced plasma samples: healthy controls, lung, HCC/liver, pancreatic, glioblastoma, gastric, colon, breast cancer). |
| **[GSE233417](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE233417)** | GTEx Noncancer Tissue Atlas (*Li et al., 2023*) | RRBS (5mC, 29 tissue types) | **Biological Reference Atlas**: Noncancer human tissue deconvolution target (cfSort framework) used for tissue-of-origin prior estimation. |

### Foundational Methodological References
1. **Song, C.-X. et al. (2017)**. *5-Hydroxymethylcytosine signatures in cell-free DNA provide information about tumor types and stages*. **Cell Research**, 27(10), 1231–1242. (GSE81314)
2. **Li, W. et al. (2017)**. *5-Hydroxymethylcytosine signatures in circulating cell-free DNA as diagnostic biomarkers for human cancers*. **Cell Research**, 27(10), 1243–1257. (GSE89570)
3. **Moss, J. et al. (2018)**. *Comprehensive human cell-type methylation atlas reveals origins of circulating cell-free DNA in health and disease*. **Nature Communications**, 9, 5068.
4. **Shen, S. Y. et al. (2018)**. *Sensitive tumour detection and classification using plasma cell-free DNA methylomes*. **Nature**, 563(7732), 579–583.
5. **Liu, M. C. et al. / CCGA Consortium (2020)**. *Sensitive and specific multi-cancer detection and localization using methylation signatures in cell-free DNA*. **Annals of Oncology**, 31(6), 745–759.
6. **Modhukur, V. et al. (2021)**. *Machine learning approaches to classify primary and metastatic cancers using tissue of origin-based DNA methylation profiles*. **Cancers**, 13(15), 3768.
7. **Conway, A.-M. et al. (2024)**. *A cfDNA methylation-based tissue-of-origin classifier for cancers of unknown primary (CUPiD)*. **Nature Communications**, 15, 3292.
8. **Nguyen, T. H. et al. (2024)**. *Tissue of origin detection for cancer tumor using low-depth cfDNA samples through combination of tumor-specific methylation atlas and genome-wide methylation density in graph convolutional neural networks*. **Journal of Translational Medicine**, 22, 618.
9. **Sun, M. et al. (2024)**. *Tissue of origin prediction for cancer of unknown primary using a targeted methylation sequencing panel*. **Clinical Epigenetics**, 16, 25.
10. **Liu, Y. et al. (2024)**. *FinaleMe: Predicting DNA methylation by the fragmentation patterns of plasma cell-free DNA*. **Nature Communications**, 15, 2790.
11. **Zhang, X. et al. (2025)**. *cfMethylPre: deep transfer learning enhances cancer detection based on circulating cell-free DNA methylation profiling*. **Briefings in Bioinformatics**, 26(3), bbaf303.
12. **Li et al. (2023)**. *cfSort: A deep-learning tissue-deconvolution model trained against a 29-tissue RRBS reference atlas*.

---

## 👥 Project Team & Acknowledgments

- **Vansh Sharma** - Department of Information Technology, Inderprastha Engineering College (IPEC), Ghaziabad
- **Shobit Yadav** - Department of Information Technology, Inderprastha Engineering College (IPEC), Ghaziabad
- **Tanishk Malik** - Department of Information Technology, Inderprastha Engineering College (IPEC), Ghaziabad

**Academic Project Mentor:**  
**Mr. Sharyar Malik**  
Department of Information Technology, Inderprastha Engineering College (IPEC), Ghaziabad

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).

