"""Stage: tune — optimize Logistic Regression hyperparameters."""

import json
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression

from common import *

# 1. Load features and prepared data
features = features_at(PREDICTION_POINT)

pit = pd.read_parquet(DATA / "features_pit.parquet")
labels = pd.read_csv(DATA / "labels_v1.csv")
split = pd.read_csv(DATA / "split_ids.csv")

data = (
    pit.merge(labels[["student_id", TARGET]], on="student_id")
       .merge(split[["student_id", "split"]], on="student_id")
)

# 2. Use training data only (never use test data for tuning)
tr = data[data["split"] == "train"]

X_train = tr[features]
y_train = to_binary(tr[TARGET])

# 3. Build the existing preprocessing + Logistic Regression pipeline
pipeline = make_pipeline(features)

# 4. Define compatible hyperparameter combinations
param_distributions = [
    {
        "clf__solver": ["liblinear"],
        "clf__penalty": ["l1", "l2"],
        "clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        "clf__class_weight": [None, "balanced"],
    },
    {
        "clf__solver": ["saga"],
        "clf__penalty": ["l1", "l2"],
        "clf__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        "clf__class_weight": [None, "balanced"],
    },
]

# 5. Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

# 6. Randomized hyperparameter search
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="f1_macro",
    cv=cv,
    random_state=SEED,
    n_jobs=1,
    verbose=1,
    refit=True,
    error_score="raise"
)

print("Starting hyperparameter optimization...")
search.fit(X_train, y_train)

# 7. Save best parameters and cross-validation score
best_params = {
    key: value
    for key, value in search.best_params_.items()
}

results = {
    "method": "RandomizedSearchCV",
    "scoring": "f1_macro",
    "cv_folds": 5,
    "n_iter": 30,
    "best_cv_macro_f1": float(search.best_score_),
    "best_params": best_params,
    "n_train": int(len(y_train)),
}

(REPORTS / "best_params.json").write_text(
    json.dumps(results, indent=2)
)

# 8. Save all search results
cv_results = pd.DataFrame(search.cv_results_)
cv_results.to_csv(REPORTS / "tuning_results.csv", index=False)

print("\n=== Hyperparameter Optimization Results ===")
print("Best CV Macro-F1:", round(search.best_score_, 4))
print("Best parameters:")
for name, value in best_params.items():
    print(f"  {name}: {value}")

print("\nSaved:")
print("  reports/best_params.json")
print("  reports/tuning_results.csv") 
