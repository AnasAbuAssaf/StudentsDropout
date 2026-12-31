"""Stage: train — fit the optimized pipeline and save model artifacts."""

import json
import hashlib

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression

from common import *

# 1. Select features available at prediction time
features = features_at(PREDICTION_POINT)

# 2. Load prepared data
pit = pd.read_parquet(DATA / "features_pit.parquet")
labels = pd.read_csv(DATA / "labels_v1.csv")
split = pd.read_csv(DATA / "split_ids.csv")

data = (
    pit.merge(
        labels[["student_id", TARGET, "label_source"]],
        on="student_id"
    )
    .merge(
        split[["student_id", "split"]],
        on="student_id"
    )
)

# 3. Use training data only
tr = data[data["split"] == "train"]
y_tr = to_binary(tr[TARGET])

# 4. Check missing-value contract
miss = float(tr[features].isna().mean().max())

gate(
    "p5_missing_rate_within_contract",
    miss <= MAX_MISSING_RATE,
    f"max column missing rate {miss:.2%} "
    f"(limit {MAX_MISSING_RATE:.0%})"
)

# 5. Load best hyperparameters
with open(REPORTS / "best_params.json") as f:
    tuning_results = json.load(f)

best_params = tuning_results["best_params"]

# 6. Build optimized Logistic Regression
optimized_clf = LogisticRegression(
    solver=best_params["clf__solver"],
    penalty=best_params["clf__penalty"],
    class_weight=best_params["clf__class_weight"],
    C=best_params["clf__C"],
    max_iter=PARAMS["model"]["max_iter"],
    random_state=SEED
)

# 7. Train optimized pipeline on all training data
model = make_pipeline(features, model=optimized_clf)
model.fit(tr[features], y_tr)

# 8. Save trained model
joblib.dump(model, MODELS / "model.joblib")

# 9. Save model metadata and data lineage
input_files = [
    DATA / "clean.parquet",
    DATA / "split_ids.csv",
    DATA / "labels_v1.csv",
    DATA / "features_pit.parquet"
]

inputs = {
    p.name: md5_file(p)
    for p in input_files
}

meta = {
    "prediction_point": PREDICTION_POINT,
    "features": features,
    "sklearn": sklearn.__version__,
    "inputs_md5": inputs,
    "data_hash": hashlib.md5(
        "".join(inputs.values()).encode()
    ).hexdigest(),
    "tuning_method": tuning_results["method"],
    "best_cv_macro_f1": tuning_results["best_cv_macro_f1"],
    "best_params": best_params,
    "n_train": int(len(tr)),
    "label_source": sorted(
        data["label_source"].unique().tolist()
    )
}

(MODELS / "model_meta.json").write_text(
    json.dumps(meta, indent=2)
)

print("Optimized model trained successfully.")
print("Training samples:", len(tr))
print("Best CV Macro-F1:", round(tuning_results["best_cv_macro_f1"], 4))
print("Saved: models/model.joblib")
print("Saved: models/model_meta.json")
print("Data hash:", meta["data_hash"])
