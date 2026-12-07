"""
Bioinformatics Data Loader and GEO Series Matrix Parser.

Parses NCBI GEO series matrix files and supplementary 5hmC matrices, filters
strictly for plasma/cfDNA samples (dropping non-plasma tissue, adjacent normal,
and cell lines), transposes feature matrices, standardizes clinical disease labels,
and provides a unified entry point supporting mock data fallbacks.

Shared Data Contract:
    - Feature matrix: pandas DataFrame, shape (n_samples, n_features), float64
    - Binary labels: pandas Series, dtype int (0=Healthy, 1=Cancer)
    - Multi-class labels: pandas Series, dtype str
      ('Healthy', 'Colorectal', 'Gastric', 'Pancreatic', 'Liver', 'Thyroid')
    - Feature names: list of strings like 'gene_BRCA1', 'gene_TP53', etc.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import gzip
import re
import pandas as pd
import numpy as np


# Allowed cfDNA / plasma positive keywords
CFDNA_KEYWORDS = ["plasma", "cfdna", "cell-free", "cell free", "serum", "circulating"]

# Negative tissue/tumor keywords to strictly exclude
EXCLUDED_KEYWORDS = ["tumor tissue", "adjacent normal", "solid tissue", "cell line", "xenograft", "primary tissue"]

# Multi-class cancer type mapping dictionary
CANCER_TYPE_MAP = {
    "colorectal": "Colorectal",
    "crc": "Colorectal",
    "colon": "Colorectal",
    "rectal": "Colorectal",
    "gastric": "Gastric",
    "stomach": "Gastric",
    "pancreatic": "Pancreatic",
    "pancreas": "Pancreatic",
    "pdac": "Pancreatic",
    "liver": "Liver",
    "hcc": "Liver",
    "hepatocellular": "Liver",
    "thyroid": "Thyroid",
    "healthy": "Healthy",
    "normal": "Healthy",
    "control": "Healthy",
}


def _parse_geo_series_matrix_metadata(matrix_path: Union[str, Path]) -> pd.DataFrame:
    """
    Extract sample metadata from a GEO series matrix file headers (!Sample_* tags).

    Args:
        matrix_path: Path to GSE series matrix file (uncompressed or .gz).

    Returns:
        DataFrame containing parsed sample metadata indexed by GSM ID.
    """
    matrix_path = Path(matrix_path)
    open_fn = gzip.open if matrix_path.suffix == ".gz" else open

    header_dict: Dict[str, List[str]] = {}
    sample_ids: List[str] = []

    with open_fn(matrix_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("!Sample_"):
                if line.startswith("!series_matrix_table_begin"):
                    break
                continue

            parts = line.split("\t")
            tag = parts[0].replace("!Sample_", "")
            values = [p.strip().strip('"') for p in parts[1:]]

            if tag == "geo_accession":
                sample_ids = values
            elif tag in header_dict:
                # Merge duplicate tags (e.g. !Sample_characteristics_ch1 appearing multiple times)
                header_dict[tag] = [
                    f"{prev}; {curr}" if curr else prev
                    for prev, curr in zip(header_dict[tag], values)
                ]
            else:
                header_dict[tag] = values

    if not sample_ids:
        raise ValueError(f"Could not find !Sample_geo_accession in {matrix_path}")

    metadata_df = pd.DataFrame(header_dict, index=sample_ids)
    return metadata_df


def _is_cfdna_plasma_sample(row: pd.Series) -> bool:
    """
    Check if a metadata row corresponds strictly to a plasma/cfDNA sample.
    """
    text_content = " ".join([str(val).lower() for val in row.values])

    # Check for excluded tissue keywords first
    for exc in EXCLUDED_KEYWORDS:
        if exc in text_content:
            return False

    # Check for presence of plasma/cfDNA keywords
    return any(keyword in text_content for keyword in CFDNA_KEYWORDS)


def _extract_disease_label(row: pd.Series) -> Tuple[int, str]:
    """
    Parse cancer type and binary status from metadata fields.

    Returns:
        (binary_label, multiclass_label)
    """
    text_content = " ".join([str(val).lower() for val in row.values])

    # Check if healthy/control
    if any(h in text_content for h in ["healthy", "normal control", "non-cancer", "healthy donor"]):
        # Verify it doesn't say "adjacent normal"
        if "adjacent normal" not in text_content:
            return 0, "Healthy"

    # Match specific cancer types
    for key, standardized_name in CANCER_TYPE_MAP.items():
        if key in ["healthy", "normal", "control"]:
            continue
        if re.search(rf"\b{key}\b", text_content):
            return 1, standardized_name

    # Default fallback if labeled generally as cancer
    if "cancer" in text_content or "tumor" in text_content or "carcinoma" in text_content:
        return 1, "Colorectal"  # Default majority/common class

    return 0, "Healthy"


def load_geo_data(
    series_matrix_path: Union[str, Path],
    processed_data_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Parse GEO series matrix and processed 5hmC table for plasma cfDNA samples.

    Steps:
      1. Parses GEO series matrix to extract per-sample metadata.
      2. Strictly filters for plasma/cfDNA samples.
      3. Drops tissue, solid tumor, and adjacent normal specimens.
      4. Loads processed 5hmC enrichment matrix.
      5. Transposes matrix from (features x samples) to (samples x features).
      6. Joins metadata labels into standard binary and multi-class Series.
      7. Returns (X_df, y_binary, y_multiclass, metadata_df).

    Args:
        series_matrix_path: Path to series matrix file (e.g. GSE89570_series_matrix.txt).
        processed_data_path: Path to supplementary expression/enrichment matrix
            (if None, attempts to extract the table directly from the series matrix).

    Returns:
        X_df: (n_samples, n_features) DataFrame of float64 5hmC values.
        y_binary: Series of binary labels (0=Healthy, 1=Cancer), int.
        y_multiclass: Series of multi-class cancer types, str.
        metadata_df: Filtered metadata DataFrame.
    """
    series_matrix_path = Path(series_matrix_path)
    if not series_matrix_path.exists():
        raise FileNotFoundError(f"Series matrix not found at: {series_matrix_path}")

    # 1. Parse metadata
    raw_meta = _parse_geo_series_matrix_metadata(series_matrix_path)

    # 2 & 3. Filter strictly for plasma cfDNA samples
    is_cfdna = raw_meta.apply(_is_cfdna_plasma_sample, axis=1)
    filtered_meta = raw_meta[is_cfdna].copy()

    if filtered_meta.empty:
        raise ValueError(
            "No plasma/cfDNA samples were found in the GEO series matrix using strict filters."
        )

    # Extract binary and multi-class labels
    labels = filtered_meta.apply(_extract_disease_label, axis=1)
    binary_labels = pd.Series([l[0] for l in labels], index=filtered_meta.index, name="is_cancer", dtype=int)
    multiclass_labels = pd.Series([l[1] for l in labels], index=filtered_meta.index, name="cancer_type", dtype=str)

    filtered_meta["is_cancer"] = binary_labels
    filtered_meta["cancer_type"] = multiclass_labels

    # 4 & 5. Load feature matrix
    if processed_data_path is not None and Path(processed_data_path).exists():
        p_path = Path(processed_data_path)
        sep = "\t" if p_path.suffix in [".tsv", ".txt"] else ","
        raw_feat_matrix = pd.read_csv(p_path, sep=sep, index_col=0)
    else:
        # Load directly from series matrix table if supplementary matrix not given
        # Find start of matrix table
        open_fn = gzip.open if series_matrix_path.suffix == ".gz" else open
        skip_rows = 0
        with open_fn(series_matrix_path, "rt", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if line.startswith("!series_matrix_table_begin"):
                    skip_rows = i + 1
                    break
        raw_feat_matrix = pd.read_csv(
            series_matrix_path,
            sep="\t",
            skiprows=skip_rows,
            comment="!",
            index_col=0,
        )

    # Align samples with filtered cfDNA metadata
    common_samples = [s for s in filtered_meta.index if s in raw_feat_matrix.columns]
    if not common_samples:
        # If columns were titled differently or GSM IDs matched transposed
        if any(s in raw_feat_matrix.index for s in filtered_meta.index):
            X_df = raw_feat_matrix.loc[filtered_meta.index]
        else:
            raise ValueError(
                f"No matching GSM sample identifiers found between metadata ({len(filtered_meta)}) "
                f"and feature matrix columns ({len(raw_feat_matrix.columns)})."
            )
    else:
        # Transpose from (features x samples) to (samples x features)
        X_df = raw_feat_matrix[common_samples].T

    # Align labels and metadata with exact matrix rows
    X_df = X_df.astype(np.float64)
    # Standardize column naming if necessary
    X_df.columns = [f"gene_{c}" if not str(c).startswith("gene_") else str(c) for c in X_df.columns]

    final_samples = X_df.index
    y_binary = binary_labels.loc[final_samples]
    y_multiclass = multiclass_labels.loc[final_samples]
    metadata_df = filtered_meta.loc[final_samples]

    return X_df, y_binary, y_multiclass, metadata_df


def load_mock_data(
    mock_dir: Union[str, Path] = "data/mock/"
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Load pre-generated mock data conforming to the Shared Data Contract.
    If files are absent, generates them on the fly.

    Args:
        mock_dir: Directory containing mock data CSV files.

    Returns:
        (X_df, y_binary, y_multiclass, metadata_df)
    """
    m_dir = Path(mock_dir)
    feat_file = m_dir / "mock_features.csv"
    bin_file = m_dir / "mock_binary_labels.csv"
    multi_file = m_dir / "mock_multiclass_labels.csv"
    meta_file = m_dir / "mock_metadata.csv"

    if not (feat_file.exists() and bin_file.exists() and multi_file.exists()):
        print(f"[INFO] Mock files not found in {m_dir}. Generating synthetic data now...")
        from src.generate_mock_data import save_mock_data
        save_mock_data(output_dir=str(m_dir))

    X_df = pd.read_csv(feat_file, index_col=0).astype(np.float64)
    y_binary = pd.read_csv(bin_file, index_col=0).iloc[:, 0].astype(int)
    y_binary.name = "is_cancer"
    y_multiclass = pd.read_csv(multi_file, index_col=0).iloc[:, 0].astype(str)
    y_multiclass.name = "cancer_type"

    metadata_df = pd.read_csv(meta_file, index_col=0) if meta_file.exists() else pd.DataFrame(index=X_df.index)

    return X_df, y_binary, y_multiclass, metadata_df


def load_data(
    use_mock: bool = True,
    series_matrix_path: Optional[str] = "data/raw/GSE89570_series_matrix.txt",
    processed_data_path: Optional[str] = None,
    mock_dir: str = "data/mock/",
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Unified entry point for loading cfDNA 5hmC dataset.

    Args:
        use_mock: If True, loads mock dataset. If False, attempts to load GEO data.
        series_matrix_path: Path to GEO series matrix file.
        processed_data_path: Optional path to processed supplementary data.
        mock_dir: Folder containing mock data.

    Returns:
        Tuple of (X_df, y_binary, y_multiclass, metadata_df) conforming to Shared Data Contract.
    """
    if use_mock:
        return load_mock_data(mock_dir=mock_dir)

    try:
        return load_geo_data(
            series_matrix_path=series_matrix_path,
            processed_data_path=processed_data_path,
        )
    except Exception as exc:
        print(f"[WARNING] Could not load GEO data ({exc}). Falling back to mock dataset.")
        return load_mock_data(mock_dir=mock_dir)


if __name__ == "__main__":
    print("[TEST] Running Data Loader module...")
    X, y_bin, y_multi, meta = load_data(use_mock=True)
    print(f"  Loaded feature matrix: shape {X.shape}")
    print(f"  Binary label distribution:\n{y_bin.value_counts()}")
    print(f"  Multi-class label distribution:\n{y_multi.value_counts()}")
