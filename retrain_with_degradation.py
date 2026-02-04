"""
Retrain Failure Meta-Model with Degradation Score Feature
STEP 5: This is the turning point - teaches the model what failure looks like
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# Paths
LOG_FILE = os.path.join("logs", "prediction_logs.csv")
MODEL_FILE = os.path.join("..", "models", "failure_predictor.pkl")
BASELINE_FILE = "baseline_metrics.json"

print("=" * 60)
print("RETRAINING FAILURE META-MODEL WITH DEGRADATION SCORE")
print("=" * 60)

# Load prediction logs
if not os.path.exists(LOG_FILE):
    print(f"❌ Error: Log file not found: {LOG_FILE}")
    print("Make some predictions first!")
    exit(1)

df = pd.read_csv(LOG_FILE)
print(f"\n✅ Loaded {len(df)} predictions from logs")

# Check if failure_label exists
if 'failure_label' not in df.columns:
    print("\n⚠️ No failure_label column found. Adding labels based on model_type...")
    df['failure_label'] = 0
    df.loc[df['model_type'] == 'bad', 'failure_label'] = 1
    df.loc[df['confidence'] < 0.65, 'failure_label'] = 1

print(f"\nFailure Distribution:")
print(df['failure_label'].value_counts())

# Calculate degradation score for each prediction
print("\n🔄 Calculating degradation scores...")

# Load baseline
import json
if os.path.exists(BASELINE_FILE):
    with open(BASELINE_FILE, 'r') as f:
        baseline = json.load(f)
    baseline_conf = baseline.get('avg_confidence', 0.63)
    print(f"✅ Baseline confidence: {baseline_conf:.2%}")
else:
    # Use good model average as baseline
    good_df = df[df['model_type'] == 'good']
    if len(good_df) > 0:
        baseline_conf = good_df['confidence'].mean()
        print(f"✅ Calculated baseline from good model: {baseline_conf:.2%}")
    else:
        baseline_conf = 0.70
        print(f"⚠️ No baseline found, using default: {baseline_conf:.2%}")

# Calculate degradation score for each row
df['degradation_score'] = df['confidence'].apply(
    lambda x: max(0, baseline_conf - x) * 0.6  # Simplified: only confidence drop
)

# Calculate PSI score (simplified - using confidence variance as proxy)
df['psi_score'] = 0.0  # Placeholder - would need proper PSI calculation

# Calculate error trend (simplified)
df['error_trend'] = (1 - df['confidence']).rolling(window=5, min_periods=1).mean()

# Prepare features for training
print("\n🔧 Preparing features...")

features = [
    'psi_score',
    'confidence',
    'latency',
    'error_trend',
    'degradation_score'  # NEW FEATURE - This is the turning point!
]

# Check if we have enough data
if len(df) < 10:
    print(f"\n⚠️ Warning: Only {len(df)} predictions. Need at least 10 for training.")
    print("Make more predictions and try again!")
    exit(1)

X = df[features].fillna(0)
y = df['failure_label']

print(f"\nFeatures: {features}")
print(f"Training samples: {len(X)}")
print(f"Failure rate: {y.mean():.2%}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y if y.sum() > 1 else None
)

print(f"\nTrain set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Train model
print("\n🤖 Training Random Forest Classifier...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42,
    class_weight='balanced'  # Handle imbalanced classes
)

model.fit(X_train, y_train)

# Evaluate
print("\n📊 Model Evaluation:")
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Healthy', 'Failure']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance
print("\n🔍 Feature Importance:")
for feature, importance in zip(features, model.feature_importances_):
    print(f"  {feature:20s}: {importance:.4f}")

# Save model
print(f"\n💾 Saving model to {MODEL_FILE}...")
os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
joblib.dump(model, MODEL_FILE)

print("\n" + "=" * 60)
print("✅ RETRAINING COMPLETE!")
print("=" * 60)
print("\nKey Improvements:")
print("  ✅ Added degradation_score feature")
print("  ✅ Trained on failure labels (bad model = failure)")
print("  ✅ Model now understands what failure looks like")
print("\nNext Steps:")
print("  1. Restart the backend: uvicorn app:app --reload")
print("  2. Make predictions with good and bad models")
print("  3. Check /failure-risk endpoint - should show correct risk levels")
print("=" * 60)
