"""
Model training, cross-validation, and benchmarking module for cfDNA 5hmC
cancer detection and tissue-of-origin prediction.
"""

from typing import Dict, Any, Optional, Tuple, List, Union
from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

import warnings
warnings.filterwarnings("ignore")

from src.evaluate import compute_binary_metrics, compute_multiclass_metrics


def get_model_configs(random_state: int = 42) -> Dict[str, Any]:
    """
    Returns dict of model name -> configured sklearn estimator.
    Models:
      - LogisticRegression(L1) with saga solver for high-dimensional genomic data
      - LinearSVC wrapped in CalibratedClassifierCV to provide probability calibration
      - RandomForestClassifier tuned for high-dimensional feature spaces
      - XGBClassifier with regularization (reg_alpha, reg_lambda) and sensible tree depth

    Each configured with sensible defaults for high-dimensional genomic data.
    """
    return {
        "logistic_regression": LogisticRegression(
            penalty="l1",
            solver="saga",
            C=0.1,
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "svm": CalibratedClassifierCV(
            estimator=LinearSVC(
                penalty="l2",
                loss="squared_hinge",
                dual=False,
                C=0.1,
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
            method="sigmoid",
            cv=3,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            max_features="sqrt",
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }


def build_full_pipeline(
    model_name: str = "xgboost",
    task: str = "binary",
    random_state: int = 42,
) -> Pipeline:
    """
    Builds complete sklearn Pipeline:
      VarianceThreshold -> StandardScaler -> SelectFromModel(L1) -> Classifier.

    Parameters
    ----------
    model_name : str
        One of 'logistic_regression', 'svm', 'random_forest', 'xgboost'.
    task : str
        'binary' for cancer vs healthy, 'multiclass' for tissue-of-origin.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    Pipeline
        Unfitted full sklearn Pipeline.
    """
    # 1. Low variance filter
    variance_selector = VarianceThreshold(threshold=0.0)

    # 2. Standard scaler
    scaler = StandardScaler()

    # 3. L1-based feature selector (SelectFromModel with LogisticRegression L1)
    l1_selector_model = LogisticRegression(
        penalty="l1",
        solver="saga",
        C=0.1,
        max_iter=1000,
        random_state=random_state,
        class_weight="balanced",
    )
    feature_selector = SelectFromModel(
        estimator=l1_selector_model,
        max_features=50,  # select up to 50 top informative genomic biomarkers
        threshold="median",
    )

    # 4. Classifier
    model_configs = get_model_configs(random_state=random_state)
    if model_name not in model_configs:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. Choose from: {list(model_configs.keys())}"
        )

    classifier = model_configs[model_name]

    # Task-specific adjustments for XGBoost
    if model_name == "xgboost":
        if task == "binary":
            classifier.set_params(
                objective="binary:logistic",
                eval_metric="logloss",
            )
        elif task == "multiclass":
            classifier.set_params(
                objective="multi:softprob",
                eval_metric="mlogloss",
            )
        else:
            raise ValueError(f"Unsupported task '{task}'. Expected 'binary' or 'multiclass'.")

    pipeline = Pipeline(
        steps=[
            ("variance_threshold", variance_selector),
            ("scaler", scaler),
            ("feature_selection", feature_selector),
            ("classifier", classifier),
        ]
    )

    return pipeline


def train_single_model(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    model_name: str = "xgboost",
    task: str = "binary",
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Trains a single model using StratifiedKFold cross-validation.
    Inside each CV fold, the full pipeline (scaling + feature selection + model)
    is fit on train and evaluated on test.

    Collects out-of-fold predictions and probabilities for unbiased evaluation.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (n_samples, n_features).
    y : pd.Series or np.ndarray
        Labels. Binary (0/1) or Multiclass (class names / strings).
    model_name : str
        Model to train.
    task : str
        'binary' or 'multiclass'.
    n_splits : int
        Number of cross-validation folds.
    random_state : int
        Random seed.

    Returns
    -------
    dict with:
      - 'cv_results': list of per-fold metrics dictionaries
      - 'mean_metrics': dict of aggregated mean and std metric scores
      - 'fitted_pipeline': pipeline fitted on the entire dataset
      - 'predictions': array of out-of-fold predictions
      - 'probabilities': array of out-of-fold predicted probabilities
      - 'classes_': array of class labels
    """
    if isinstance(X, pd.DataFrame):
        X_df = X
    else:
        X_df = pd.DataFrame(X)

    y_series = pd.Series(y) if not isinstance(y, pd.Series) else y
    n_samples = len(X_df)

    # Convert y labels if needed for models like XGBoost in multiclass
    unique_classes = np.sort(y_series.unique())
    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
    idx_to_class = {idx: cls for idx, cls in enumerate(unique_classes)}
    n_classes = len(unique_classes)

    # For multiclass, prepare numeric encoded series for estimators that require integer labels (e.g. XGBoost)
    if task == "multiclass" and (
        y_series.dtype == object or isinstance(unique_classes[0], str)
    ):
        y_numeric = y_series.map(class_to_idx).to_numpy()
        is_string_multiclass = True
    else:
        y_numeric = y_series.to_numpy()
        is_string_multiclass = False

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_predictions = np.empty(n_samples, dtype=object if is_string_multiclass else y_series.dtype)
    if task == "binary":
        oof_probabilities = np.zeros(n_samples, dtype=np.float64)
    else:
        oof_probabilities = np.zeros((n_samples, n_classes), dtype=np.float64)

    cv_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_df, y_series)):
        X_train, X_val = X_df.iloc[train_idx], X_df.iloc[val_idx]
        y_train_raw, y_val_raw = y_series.iloc[train_idx], y_series.iloc[val_idx]
        y_train_fit = y_numeric[train_idx] if is_string_multiclass else y_train_raw
        y_val_fit = y_numeric[val_idx] if is_string_multiclass else y_val_raw

        fold_pipeline = build_full_pipeline(
            model_name=model_name,
            task=task,
            random_state=random_state + fold_idx,
        )

        fold_pipeline.fit(X_train, y_train_fit)

        # Predict and predict_proba
        fold_preds = fold_pipeline.predict(X_val)
        fold_probs = fold_pipeline.predict_proba(X_val)

        if task == "binary":
            # Probability for positive class (1)
            # Check pipeline classifier classes
            classifier_step = fold_pipeline.named_steps["classifier"]
            classes_in_clf = getattr(classifier_step, "classes_", np.array([0, 1]))
            if len(classes_in_clf) == 2 and classes_in_clf[1] == 1:
                pos_col = 1
            else:
                pos_col = np.where(classes_in_clf == 1)[0][0] if 1 in classes_in_clf else -1

            val_pos_probs = fold_probs[:, pos_col] if pos_col >= 0 else fold_probs[:, -1]
            oof_probabilities[val_idx] = val_pos_probs
            oof_predictions[val_idx] = fold_preds

            # Per-fold metrics
            fold_metrics = compute_binary_metrics(
                y_true=y_val_raw.to_numpy(),
                y_pred=fold_preds,
                y_prob=val_pos_probs,
            )
            # Remove raw ROC curve arrays from per-fold scalar summary
            scalar_metrics = {k: v for k, v in fold_metrics.items() if k not in ["fpr", "tpr"]}
            scalar_metrics["fold"] = fold_idx + 1
            cv_results.append(scalar_metrics)

        else:  # multiclass
            # Map predictions back to original strings if encoded
            if is_string_multiclass:
                fold_preds_decoded = np.array([idx_to_class[int(p)] for p in fold_preds])
                oof_predictions[val_idx] = fold_preds_decoded
                pred_eval = fold_preds_decoded
                true_eval = y_val_raw.to_numpy()
            else:
                oof_predictions[val_idx] = fold_preds
                pred_eval = fold_preds
                true_eval = y_val_fit

            oof_probabilities[val_idx, :] = fold_probs

            fold_metrics = compute_multiclass_metrics(
                y_true=true_eval,
                y_pred=pred_eval,
                y_prob=fold_probs,
                class_names=list(unique_classes),
            )
            scalar_metrics = {
                k: v
                for k, v in fold_metrics.items()
                if k not in ["confusion_matrix", "per_class_metrics", "classification_report"]
            }
            scalar_metrics["fold"] = fold_idx + 1
            cv_results.append(scalar_metrics)

    # Compute mean and std metrics across folds
    metric_keys = [k for k in cv_results[0].keys() if k != "fold"]
    mean_metrics = {}
    for k in metric_keys:
        vals = [res[k] for res in cv_results]
        mean_metrics[f"{k}_mean"] = float(np.mean(vals))
        mean_metrics[f"{k}_std"] = float(np.std(vals))

    # Fit final pipeline on all data
    final_pipeline = build_full_pipeline(
        model_name=model_name,
        task=task,
        random_state=random_state,
    )
    y_final_fit = y_numeric if is_string_multiclass else y_series
    final_pipeline.fit(X_df, y_final_fit)

    return {
        "model_name": model_name,
        "task": task,
        "cv_results": cv_results,
        "mean_metrics": mean_metrics,
        "fitted_pipeline": final_pipeline,
        "predictions": oof_predictions,
        "probabilities": oof_probabilities,
        "classes_": unique_classes,
    }


def train_all_models(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    task: str = "binary",
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """
    Benchmarks all 4 supported models:
      - 'logistic_regression'
      - 'svm'
      - 'random_forest'
      - 'xgboost'

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (n_samples, n_features).
    y : pd.Series or np.ndarray
        Labels.
    task : str
        'binary' or 'multiclass'.
    n_splits : int
        Number of cross-validation folds.
    random_state : int
        Random seed.

    Returns
    -------
    dict of model_name -> results_dict.
    """
    model_names = ["logistic_regression", "svm", "random_forest", "xgboost"]
    all_results = {}

    for name in model_names:
        print(f"Training and evaluating model: {name} (task={task})...")
        results = train_single_model(
            X=X,
            y=y,
            model_name=name,
            task=task,
            n_splits=n_splits,
            random_state=random_state,
        )
        all_results[name] = results

    return all_results


def save_model(
    pipeline: Pipeline,
    model_name: str,
    task: str,
    output_dir: Union[str, Path] = "saved_models/",
) -> str:
    """
    Saves trained pipeline to joblib file.

    Parameters
    ----------
    pipeline : Pipeline
        Trained sklearn Pipeline.
    model_name : str
        Model identifier.
    task : str
        'binary' or 'multiclass'.
    output_dir : str or Path
        Directory where model file is stored.

    Returns
    -------
    str
        Path to saved model file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    filename = output_path / f"{model_name}_{task}_pipeline.joblib"
    joblib.dump(pipeline, filename)
    print(f"Model successfully saved to {filename}")
    return str(filename)


def load_model(
    model_name: str,
    task: str,
    model_dir: Union[str, Path] = "saved_models/",
) -> Pipeline:
    """
    Loads a saved pipeline from joblib file.

    Parameters
    ----------
    model_name : str
        Model identifier.
    task : str
        'binary' or 'multiclass'.
    model_dir : str or Path
        Directory where model file was saved.

    Returns
    -------
    Pipeline
        Loaded sklearn Pipeline.
    """
    model_path = Path(model_dir) / f"{model_name}_{task}_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    pipeline = joblib.load(model_path)
    print(f"Model successfully loaded from {model_path}")
    return pipeline
