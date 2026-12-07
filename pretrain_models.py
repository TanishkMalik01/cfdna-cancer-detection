"""
Pre-train all models and save them so the Streamlit dashboard loads instantly.
Run: python pretrain_models.py
"""
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")

import time
from src.generate_mock_data import generate_mock_dataset
from src.models import train_single_model, save_model

print("=" * 60)
print("PRE-TRAINING ALL MODELS FOR INSTANT DASHBOARD LOADING")
print("=" * 60)

# Generate mock data
print("\n[1/3] Generating synthetic cfDNA 5hmC dataset...")
X, y_binary, y_multi, features = generate_mock_dataset(
    n_samples=300, n_features=5000, random_state=42
)
print(f"  Shape: {X.shape}, Classes: {y_multi.value_counts().to_dict()}")

# Train binary models
models = ["logistic_regression", "svm", "random_forest", "xgboost"]
from pathlib import Path
saved_dir = Path("saved_models")
saved_dir.mkdir(parents=True, exist_ok=True)

print("\n[2/3] Training BINARY models (Cancer vs Healthy)...")
for i, m in enumerate(models, 1):
    target_path = saved_dir / f"{m}_binary_pipeline.joblib"
    if target_path.exists():
        print(f"  [{i}/4] {m} binary already saved at {target_path}, skipping!")
        continue
    t0 = time.time()
    print(f"  [{i}/4] Training {m}...", end=" ", flush=True)
    res = train_single_model(X, y_binary, model_name=m, task="binary", n_splits=5)
    save_model(res["fitted_pipeline"], m, "binary", output_dir="saved_models/")
    elapsed = time.time() - t0
    bal_acc = res["mean_metrics"].get("balanced_accuracy_mean", 0)
    print(f"Done ({elapsed:.1f}s) | Balanced Acc: {bal_acc:.3f}")

print("\n[3/3] Training MULTICLASS models (Tissue-of-Origin)...")
for i, m in enumerate(models, 1):
    target_path = saved_dir / f"{m}_multiclass_pipeline.joblib"
    if target_path.exists():
        print(f"  [{i}/4] {m} multiclass already saved at {target_path}, skipping!")
        continue
    t0 = time.time()
    print(f"  [{i}/4] Training {m}...", end=" ", flush=True)
    res = train_single_model(X, y_multi, model_name=m, task="multiclass", n_splits=5)
    save_model(res["fitted_pipeline"], m, "multiclass", output_dir="saved_models/")
    elapsed = time.time() - t0
    bal_acc = res["mean_metrics"].get("balanced_accuracy_mean", 0)
    print(f"Done ({elapsed:.1f}s) | Balanced Acc: {bal_acc:.3f}")

print("\n" + "=" * 60)
print("ALL MODELS PRE-TRAINED AND SAVED!")
print("Now run: streamlit run app/streamlit_app.py")
print("The dashboard will load instantly.")
print("=" * 60)
