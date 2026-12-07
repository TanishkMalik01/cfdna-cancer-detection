"""
Data Preprocessing Utilities for cfDNA 5hmC Sequencing Profiles.

Implements bioinformatics normalization (Counts Per Million log2 transformation),
low-variance genomic feature filtering, and Z-score standardization.
All functions preserve pandas DataFrame structures and column/index annotations.
"""

from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def log2_cpm_transform(X: pd.DataFrame, prior_count: float = 1.0) -> pd.DataFrame:
    """
    Apply Counts Per Million (CPM) normalization followed by log2 transformation:
        log2(CPM + prior_count) = log2((X / library_size) * 1e6 + prior_count)

    If values are already normalized/small, applies log2(X + prior_count) safely.

    Args:
        X: pandas DataFrame of shape (n_samples, n_features) with non-negative counts.
        prior_count: Pseudo-count added before log2 transformation (default: 1.0).

    Returns:
        Transformed pandas DataFrame with matching index and column names.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, received {type(X)}")

    # Compute library sizes (sum per sample / row)
    lib_sizes = X.sum(axis=1)

    # If already normalized (e.g. median sum is small or mock floats), standard log2(X+1)
    if lib_sizes.median() < 1000.0:
        transformed = np.log2(np.maximum(X.values, 0.0) + prior_count)
    else:
        # CPM calculation: (reads_in_gene / total_reads_in_sample) * 1,000,000
        cpm = (X.div(lib_sizes, axis=0) * 1e6).fillna(0.0)
        transformed = np.log2(cpm.values + prior_count)

    return pd.DataFrame(transformed, index=X.index, columns=X.columns, dtype=np.float64)


def remove_low_variance(
    X: pd.DataFrame,
    threshold: float = 0.01,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Filter out near-zero variance genomic features across samples.

    Args:
        X: pandas DataFrame of shape (n_samples, n_features).
        threshold: Minimum sample variance required to retain a feature.

    Returns:
        X_filtered: pandas DataFrame containing only high-variance features.
        kept_mask: Boolean numpy array indicating retained feature columns.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, received {type(X)}")

    variances = X.var(axis=0).values
    kept_mask = variances > threshold

    # Safety: retain at least top 100 features if threshold is overly aggressive
    if np.sum(kept_mask) < 50:
        top_indices = np.argsort(variances)[-min(100, len(variances)):]
        kept_mask = np.zeros(len(variances), dtype=bool)
        kept_mask[top_indices] = True

    X_filtered = X.loc[:, kept_mask].copy()
    return X_filtered, kept_mask


def z_score_normalize(
    X: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Standardize features by removing the mean and scaling to unit variance (Z-score).

    Args:
        X: pandas DataFrame of shape (n_samples, n_features).
        scaler: Pre-fitted sklearn StandardScaler instance (optional).
        fit: If True, fit the scaler on X; otherwise, apply existing fitted scaler.

    Returns:
        X_scaled: Standardized pandas DataFrame.
        scaler: Fitted StandardScaler instance.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, received {type(X)}")

    if scaler is None:
        scaler = StandardScaler()

    if fit:
        scaled_values = scaler.fit_transform(X.values)
    else:
        scaled_values = scaler.transform(X.values)

    X_scaled = pd.DataFrame(
        scaled_values,
        index=X.index,
        columns=X.columns,
        dtype=np.float64,
    )
    return X_scaled, scaler


def preprocess_pipeline(
    X: pd.DataFrame,
    fit: bool = True,
    scaler: Optional[StandardScaler] = None,
    variance_threshold: float = 0.01,
    feature_mask: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, StandardScaler, np.ndarray]:
    """
    Full sequential preprocessing pipeline:
      1. log2(CPM + 1) transformation
      2. Low-variance feature elimination (applied during fit)
      3. Z-score standard scaling

    Args:
        X: Raw counts / enrichment pandas DataFrame.
        fit: Whether to fit transformers or use pre-computed masks/scalers.
        scaler: Pre-fitted StandardScaler (required if fit=False).
        variance_threshold: Minimum feature variance.
        feature_mask: Boolean mask of features to retain (used when fit=False).

    Returns:
        X_processed: Fully processed pandas DataFrame.
        scaler: Fitted StandardScaler.
        feature_mask: Boolean mask of retained features.
    """
    # 1. log2(CPM+1)
    X_log = log2_cpm_transform(X)

    # 2. Variance filtering
    if fit:
        X_var, feature_mask = remove_low_variance(X_log, threshold=variance_threshold)
    else:
        if feature_mask is not None:
            X_var = X_log.iloc[:, feature_mask].copy()
        else:
            X_var = X_log.copy()
            feature_mask = np.ones(X.shape[1], dtype=bool)

    # 3. Z-score scaling
    X_scaled, fitted_scaler = z_score_normalize(X_var, scaler=scaler, fit=fit)

    return X_scaled, fitted_scaler, feature_mask


if __name__ == "__main__":
    print("[TEST] Running Preprocessing module test...")
    from src.generate_mock_data import generate_mock_dataset

    X_mock, y_bin, _, _ = generate_mock_dataset(n_samples=50, n_features=100)
    X_proc, sc, mask = preprocess_pipeline(X_mock, fit=True)
    print(f"  Raw shape: {X_mock.shape} -> Processed shape: {X_proc.shape}")
    print(f"  Mean of processed features (first 5): {X_proc.iloc[:, :5].mean().values.round(3)}")
    print(f"  Std of processed features (first 5):  {X_proc.iloc[:, :5].std().values.round(3)}")
