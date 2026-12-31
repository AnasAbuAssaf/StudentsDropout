"""Stage: evaluate — evaluate the saved model on the fixed test set."""

import json

import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from common import *

# 1. Load features available at the prediction point
features = features_at(PREDICTION_POINT)

# 2. Load the prepared data
pit = pd.read_parquet(DATA / "features_pit.parquet")
labels = pd.read_csv(DATA / "labels_v1.csv")
split = pd.read_csv(DATA / "split_ids.csv")

# 3. Reconstruct the same fixed test set used during training
data = (
    pit.merge(labels[["student_id", TARGET]], on="student_id")
       .merge(split[["student_id", "split"]], on="student_id")
)

test = data[data["split"] == "test"]

X_test = test[features]
y_test = to_binary(test[TARGET])

# 4. Load the trained model
model = joblib.load(MODELS / "model.joblib")

# 5. Generate predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 6. Calculate evaluation metrics
metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred, zero_division=0)),
    "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
    "roc_auc": float(roc_auc_score(y_test, y_prob)),
    "n_test": int(len(y_test)),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).tolist(),
    "classification_report": classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Not Dropout", "Dropout"],
        output_dict=True,
        zero_division=0,
    ),
}

# 7. Save evaluation report
output_path = REPORTS / "evaluation_report.json"
output_path.write_text(json.dumps(metrics, indent=2))

# 8. Print results
print("=== Model Evaluation ===")
for name, value in metrics.items():
    if name not in ("confusion_matrix", "classification_report"):
        print(f"{name}: {value}")

print("Confusion Matrix:")
print(metrics["confusion_matrix"])

print(f"Evaluation report saved to: {output_path}")
