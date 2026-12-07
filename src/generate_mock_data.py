"""
Synthetic cfDNA 5hmC Data Generator.

Generates realistic synthetic cell-free DNA 5-hydroxymethylcytosine (5hmC)
sequencing data to facilitate offline pipeline execution, unit testing,
and Streamlit dashboard demonstrations without requiring live GEO downloads.

Shared Data Contract:
    - Feature matrix: pandas DataFrame, shape (n_samples, n_features), float64
    - Binary labels: pandas Series, dtype int (0=Healthy, 1=Cancer)
    - Multi-class labels: pandas Series, dtype str
      ('Healthy', 'Colorectal', 'Gastric', 'Pancreatic', 'Liver', 'Thyroid')
    - Feature names: list of strings like 'gene_BRCA1', 'gene_TP53', etc.
"""

from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd


# Curated list of ~200 real cancer-associated and epigenetic genes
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
    "ALB", "TTR", "TG", "TSHR", "PAX8", "NKX2-1", "CDX2", "CK19", "CK20",
    "CA19-9", "AMY2A", "PRSS1", "SPINK1", "CFTR", "CLDN18", "TFF1", "GKN1",
    "PGC", "PGA3", "MLH1", "MSH2", "MSH6", "PMS2", "POLE", "POLD1", "MUTYH",
    "OGG1", "ERCC1", "ERCC2", "XPA", "XPC", "RAD51", "FANCA", "FANCD2",
    "NBN", "RAD50", "MRE11", "SMO", "PTCH1", "GLI1", "WNT1", "WNT3A",
    "AXIN1", "AXIN2", "DKK1", "SFRP1", "TGFB1", "TGFBR1", "TGFBR2", "BMP4",
    "SMAD2", "SMAD3", "JAK1", "JAK2", "STAT3", "STAT5A", "SOCS1", "SOCS3",
    "PTPN11", "CBL", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KB1", "EIF4EBP1",
    "ALDH1A1", "PROM1", "CD44", "ITGB1", "MMP2", "MMP9", "TIMP1", "LOX",
]


def generate_mock_dataset(
    n_samples: int = 300,
    n_features: int = 5000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Generate synthetic cfDNA 5hmC counts and associated cancer diagnosis labels.

    Healthy samples exhibit baseline genome-wide 5hmC modification, while
    tumors present both global cancer-shared signatures and tissue-of-origin
    specific hyper/hypo-hydroxymethylation peaks. Realistic Gaussian noise
    is injected to yield realistic classifier accuracies (~85-92%).

    Args:
        n_samples: Total number of plasma samples to generate (default: 300).
        n_features: Number of genomic feature bins / genes (default: 5000).
        random_state: Seed for numpy pseudo-random generator.

    Returns:
        X_df: pandas DataFrame of shape (n_samples, n_features), float64.
        y_binary: pandas Series of binary labels (0=Healthy, 1=Cancer), int.
        y_multiclass: pandas Series of multi-class cancer types, str.
        feature_names: List of feature names formatted as 'gene_<NAME>'.
    """
    rng = np.random.default_rng(random_state)

    # Class distribution matching specifications
    cohort_specs = [
        ("Healthy", 90, 0),
        ("Colorectal", 42, 1),
        ("Gastric", 42, 1),
        ("Pancreatic", 42, 1),
        ("Liver", 42, 1),
        ("Thyroid", 42, 1),
    ]

    total_specified = sum(count for _, count, _ in cohort_specs)
    if n_samples != total_specified:
        # Scale proportionally if user requests custom n_samples
        proportions = [count / total_specified for _, count, _ in cohort_specs]
        counts = [int(round(p * n_samples)) for p in proportions]
        counts[0] += n_samples - sum(counts)  # adjust remainder to healthy
        cohort_specs = [
            (name, counts[i], binary_val)
            for i, (name, _, binary_val) in enumerate(cohort_specs)
        ]

    # Assemble sample IDs and label vectors
    multiclass_labels = []
    binary_labels = []
    sample_ids = []

    for cancer_type, count, binary_val in cohort_specs:
        prefix = cancer_type[:3].upper()
        for idx in range(1, count + 1):
            sample_ids.append(f"{prefix}_{idx:03d}")
            multiclass_labels.append(cancer_type)
            binary_labels.append(binary_val)

    actual_n_samples = len(sample_ids)

    # 1. Generate Feature Names
    unique_cancer_genes = sorted(list(set(CANCER_GENES)))
    n_cancer_genes = len(unique_cancer_genes)

    feature_names = [f"gene_{g}" for g in unique_cancer_genes]
    if n_features > n_cancer_genes:
        needed = n_features - n_cancer_genes
        feature_names.extend([f"gene_{i:04d}" for i in range(1, needed + 1)])
    else:
        feature_names = feature_names[:n_features]

    # 2. Simulate baseline 5hmC read counts
    # cfDNA 5hmC counts typically follow a log-normal / negative binomial distribution
    # Baseline mean expression per feature:
    baseline_log_mean = rng.uniform(2.5, 6.0, size=n_features)
    baseline_sd = rng.uniform(0.3, 0.7, size=n_features)

    # Initialize data matrix with baseline healthy signal + standard biological noise
    data = rng.normal(
        loc=baseline_log_mean,
        scale=baseline_sd,
        size=(actual_n_samples, n_features),
    )

    # 3. Define Marker Genes
    # General pan-cancer markers (~100 genes)
    pan_cancer_indices = np.arange(0, min(100, n_features))

    # Tissue-of-origin specific markers (~60 genes each)
    tissue_indices = {
        "Colorectal": np.arange(100, min(160, n_features)),
        "Gastric": np.arange(160, min(220, n_features)),
        "Pancreatic": np.arange(220, min(280, n_features)),
        "Liver": np.arange(280, min(340, n_features)),
        "Thyroid": np.arange(340, min(400, n_features)),
    }

    # Signal modulation parameters:
    # Cancer cell-free fraction typically 1-10% of total cfDNA, but 5hmC is hyper-enriched
    # in promoter/gene bodies of oncogenes and depleted in tumor suppressors.
    pan_effect = rng.choice([-1.2, 1.4], size=len(pan_cancer_indices), p=[0.35, 0.65])

    for i, (ctype, bval) in enumerate(zip(multiclass_labels, binary_labels)):
        if bval == 1:
            # Add pan-cancer signature with slight per-sample heterogeneity
            sample_cfdna_fraction = rng.uniform(0.65, 1.35)
            data[i, pan_cancer_indices] += pan_effect * sample_cfdna_fraction

            # Add tissue-specific signature
            if ctype in tissue_indices:
                t_idx = tissue_indices[ctype]
                t_effect = rng.choice([-1.8, 2.0], size=len(t_idx), p=[0.25, 0.75])
                data[i, t_idx] += t_effect * sample_cfdna_fraction

    # 4. Add technical batch/sequencing noise (calibrated for 85-92% ML accuracy)
    technical_noise = rng.normal(loc=0.0, scale=0.85, size=(actual_n_samples, n_features))
    data += technical_noise

    # Ensure strictly positive values mimicking normalized read abundance
    data = np.clip(data, a_min=0.01, a_max=None)

    # Convert to DataFrames conforming to Shared Data Contract
    X_df = pd.DataFrame(data, index=sample_ids, columns=feature_names, dtype=np.float64)
    y_binary = pd.Series(binary_labels, index=sample_ids, name="is_cancer", dtype=int)
    y_multiclass = pd.Series(multiclass_labels, index=sample_ids, name="cancer_type", dtype=str)

    return X_df, y_binary, y_multiclass, feature_names


def save_mock_data(output_dir: str = "data/mock/") -> Tuple[Path, Path, Path, Path]:
    """
    Generate synthetic dataset and persist as CSV artifacts.

    Args:
        output_dir: Directory path where mock data CSV files will be stored.

    Returns:
        Tuple of paths to saved files:
        (features_path, binary_labels_path, multiclass_labels_path, metadata_path)
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    X_df, y_binary, y_multiclass, _ = generate_mock_dataset(
        n_samples=300,
        n_features=5000,
        random_state=42,
    )

    # Build comprehensive clinical metadata DataFrame
    metadata_df = pd.DataFrame(
        {
            "sample_id": X_df.index,
            "sample_type": "cell-free DNA plasma",
            "is_cancer": y_binary.values,
            "cancer_type": y_multiclass.values,
            "source_name": [
                f"Human plasma cfDNA - {ct}" for ct in y_multiclass.values
            ],
            "technology": "5hmC-Seal sequencing",
        },
        index=X_df.index,
    )

    feat_file = out_path / "mock_features.csv"
    bin_file = out_path / "mock_binary_labels.csv"
    multi_file = out_path / "mock_multiclass_labels.csv"
    meta_file = out_path / "mock_metadata.csv"

    X_df.to_csv(feat_file)
    y_binary.to_frame().to_csv(bin_file)
    y_multiclass.to_frame().to_csv(multi_file)
    metadata_df.to_csv(meta_file)

    print(f"[INFO] Mock dataset successfully generated at: {out_path.resolve()}")
    print(f"       Features shape: {X_df.shape}")
    print(f"       Class counts:\n{y_multiclass.value_counts()}")

    return feat_file, bin_file, multi_file, meta_file


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic cfDNA 5hmC cancer detection dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/mock/",
        help="Target folder for generated CSV files",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=300,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=5000,
        help="Number of genomic features to generate",
    )
    args = parser.parse_args()

    save_mock_data(output_dir=args.output_dir)
