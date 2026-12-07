"""
Machine Learning for Multi-Cancer Detection and Tissue-of-Origin Prediction
Using cfDNA 5hmC Methylation.

This package provides data loading, preprocessing, feature selection,
model training, evaluation, and interactive dashboard utilities.
"""

__version__ = "0.1.0"
__author__ = "Final Year Project Team"

from src.data_loader import load_data, load_geo_data, load_mock_data
from src.generate_mock_data import generate_mock_dataset, save_mock_data
from src.preprocessing import (
    log2_cpm_transform,
    remove_low_variance,
    z_score_normalize,
    preprocess_pipeline,
)
from src.feature_selection import (
    lasso_feature_selector,
    mutual_info_selector,
    build_feature_selection_pipeline,
)

__all__ = [
    "load_data",
    "load_geo_data",
    "load_mock_data",
    "generate_mock_dataset",
    "save_mock_data",
    "log2_cpm_transform",
    "remove_low_variance",
    "z_score_normalize",
    "preprocess_pipeline",
    "lasso_feature_selector",
    "mutual_info_selector",
    "build_feature_selection_pipeline",
]
