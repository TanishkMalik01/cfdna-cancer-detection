"""
Nested Cross-Validation-Safe Feature Selection for cfDNA 5hmC Profiles.

CRITICAL BIOINFORMATICS & DATA INTEGRITY NOTICE:
=============================================================================
WARNING: DATA LEAKAGE PREVENTION!
Feature selection (L1-penalized LASSO, mutual information ranking, etc.)
MUST NEVER be performed on the complete dataset prior to cross-validation splits.
Selecting biomarkers on the full cohort before train-test partitioning leaks
test label information into feature choice, yielding falsely optimistic AUROC
and severely degrading real-world generalizability.

All methods provided here MUST ONLY be invoked:
  1. Strictly inside the training fold of a cross-validation loop, OR
  2. As an scikit-learn Pipeline stage (e.g. via build_feature_selection_pipeline)
     where fit() is isolated to the training partition.
=============================================================================
"""

from typing import List, Optional, Tuple, Union
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def lasso_feature_selector(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    C: float = 0.1,
    max_iter: int = 2000,
    random_state: int = 42,
    feature_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Select non-zero biomarker features using L1-regularized Logistic Regression (LASSO).

    WARNING: Only invoke inside training partitions to avert data leakage.

    Args:
        X: Training features, shape (n_train_samples, n_features).
        y: Target labels (binary or multi-class encoded).
        C: Inverse regularization strength. Smaller values enforce sparser feature sets.
        max_iter: Maximum optimization iterations for solver convergence.
        random_state: Random state seed.
        feature_names: Optional explicit list of feature names.

    Returns:
        mask: Boolean numpy array of shape (n_features,) indicating selected features.
        selected_features: List of string names for selected features.
    """
    if isinstance(X, pd.DataFrame):
        names = list(X.columns)
        X_mat = X.values
    else:
        names = feature_names if feature_names else [f"feature_{i}" for i in range(X.shape[1])]
        X_mat = X

    y_arr = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else y

    # L1-regularized logistic regression with liblinear / saga solver
    lasso = LogisticRegression(
        penalty="l1",
        C=C,
        solver="saga",
        max_iter=max_iter,
        random_state=random_state,
        class_weight="balanced",
    )
    lasso.fit(X_mat, y_arr)

    # In multi-class, coef_ is (n_classes, n_features); in binary, (1, n_features)
    if lasso.coef_.ndim == 2:
        non_zero = np.any(np.abs(lasso.coef_) > 1e-6, axis=0)
    else:
        non_zero = np.abs(lasso.coef_) > 1e-6

    # If regularization was too stringent, retain top features by magnitude
    if np.sum(non_zero) < 10:
        max_coefs = np.max(np.abs(lasso.coef_), axis=0) if lasso.coef_.ndim == 2 else np.abs(lasso.coef_)
        top_k = min(50, len(max_coefs))
        top_idx = np.argsort(max_coefs)[-top_k:]
        non_zero = np.zeros(len(max_coefs), dtype=bool)
        non_zero[top_idx] = True

    selected_features = [names[i] for i, sel in enumerate(non_zero) if sel]
    return non_zero, selected_features


def mutual_info_selector(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    n_features: int = 200,
    random_state: int = 42,
    feature_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Rank and select top features using mutual information with the target label.

    WARNING: Only invoke inside training partitions to avert data leakage.

    Args:
        X: Training features, shape (n_train_samples, n_features).
        y: Target labels.
        n_features: Number of top informative features to retain.
        random_state: Seed for pseudo-random number generation.
        feature_names: Optional list of feature names.

    Returns:
        mask: Boolean mask array of shape (n_features,).
        selected_features: List of top selected feature names.
        mi_scores: Array of mutual information scores for all features.
    """
    if isinstance(X, pd.DataFrame):
        names = list(X.columns)
        X_mat = X.values
    else:
        names = feature_names if feature_names else [f"feature_{i}" for i in range(X.shape[1])]
        X_mat = X

    y_arr = y.values if isinstance(y, (pd.Series, pd.DataFrame)) else y

    mi_scores = mutual_info_classif(X_mat, y_arr, random_state=random_state)
    n_select = min(n_features, len(mi_scores))

    top_indices = np.argsort(mi_scores)[-n_select:]
    mask = np.zeros(len(mi_scores), dtype=bool)
    mask[top_indices] = True

    selected_features = [names[i] for i in top_indices]
    return mask, selected_features, mi_scores


def build_feature_selection_pipeline(
    method: str = "lasso",
    C: float = 0.1,
    k_features: int = 200,
    variance_thresh: float = 0.01,
    random_state: int = 42,
) -> Pipeline:
    """
    Construct a scikit-learn Pipeline fragment embedding variance thresholding,
    standardization, and feature selection.

    Because this is an sklearn Pipeline object, it can be passed directly to
    cross_val_score, GridSearchCV, or nested CV loops, guaranteeing that
    feature selection parameters are estimated solely on training folds.

    Args:
        method: Feature selection technique ('lasso' or 'mutual_info').
        C: Inverse L1 regularization penalty for 'lasso' mode.
        k_features: Number of features to select in 'mutual_info' mode.
        variance_thresh: Cutoff for removing low-variance columns.
        random_state: Random state seed.

    Returns:
        sklearn Pipeline containing [var_thresh, scaler, selector].
    """
    steps = [
        ("variance_filter", VarianceThreshold(threshold=variance_thresh)),
        ("scaler", StandardScaler()),
    ]

    if method.lower() == "lasso":
        selector = SelectFromModel(
            estimator=LogisticRegression(
                penalty="l1",
                C=C,
                solver="saga",
                max_iter=2000,
                random_state=random_state,
                class_weight="balanced",
            ),
            threshold="mean",
        )
        steps.append(("selector", selector))

    elif method.lower() in ["mutual_info", "mi"]:
        selector = SelectKBest(
            score_func=lambda X, y: mutual_info_classif(X, y, random_state=random_state),
            k=k_features,
        )
        steps.append(("selector", selector))

    else:
        raise ValueError(f"Unknown feature selection method '{method}'. Choose 'lasso' or 'mutual_info'.")

    return Pipeline(steps)


if __name__ == "__main__":
    print("[TEST] Running Feature Selection validation...")
    from src.generate_mock_data import generate_mock_dataset

    X_mock, y_bin, _, _ = generate_mock_dataset(n_samples=60, n_features=250)

    # Test LASSO selector
    mask_lasso, sel_lasso = lasso_feature_selector(X_mock, y_bin, C=0.2)
    print(f"  LASSO selector chosen features: {len(sel_lasso)} (e.g., {sel_lasso[:5]})")

    # Test MI selector
    mask_mi, sel_mi, _ = mutual_info_selector(X_mock, y_bin, n_features=30)
    print(f"  Mutual Info top chosen features: {len(sel_mi)} (e.g., {sel_mi[:5]})")

    # Test Pipeline construction
    pipe = build_feature_selection_pipeline(method="lasso", C=0.1)
    X_trans = pipe.fit_transform(X_mock, y_bin)
    print(f"  Pipeline transformed matrix shape: {X_trans.shape}")
