"""Reproduce an educational loan approval classification analysis.

Usage:
    python loan_analysis.py path/to/loan_approval_decision_tree.csv

Outputs are written to analysis_output/ beside this script.
The input CSV is not included in this repository.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python loan_analysis.py path/to/loan_approval_decision_tree.csv")

    data = pd.read_csv(sys.argv[1])
    required = {"Applicant_ID", "Loan_Approved"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    target = data["Loan_Approved"].map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Loan_Approved must contain only 'No' and 'Yes' labels")

    features = data.drop(columns=["Applicant_ID", "Loan_Approved"])
    if features.isna().any().any():
        raise ValueError("Missing predictors require a documented handling rule")

    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric_columns),
            ("category", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ]
    )

    def make_pipeline() -> Pipeline:
        return Pipeline(
            [
                ("prep", preprocessor),
                ("tree", DecisionTreeClassifier(random_state=42)),
            ]
        )

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        stratify=target,
        random_state=42,
    )

    baseline = make_pipeline().fit(X_train, y_train)
    parameter_grid = {
        "tree__criterion": ["gini", "entropy"],
        "tree__max_depth": [3, 4, 5, 6, None],
        "tree__min_samples_split": [2, 10, 20],
        "tree__min_samples_leaf": [1, 5, 10, 20],
        "tree__ccp_alpha": [0, 0.001, 0.005],
    }
    search = GridSearchCV(
        make_pipeline(),
        parameter_grid,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5),
        n_jobs=1,
    ).fit(X_train, y_train)

    selected = search.best_estimator_
    prediction = selected.predict(X_test)
    report = classification_report(
        y_test,
        prediction,
        labels=[0, 1],
        target_names=["Rejected", "Approved"],
        output_dict=True,
        zero_division=0,
    )

    output_dir = Path(__file__).resolve().parent / "analysis_output"
    output_dir.mkdir(exist_ok=True)
    feature_names = selected.named_steps["prep"].get_feature_names_out()
    importances = pd.Series(
        selected.named_steps["tree"].feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    numeric_summary = features[numeric_columns].describe().T
    numeric_summary.to_csv(output_dir / "statistics.csv")
    importances.to_csv(output_dir / "importance.csv")
    pd.DataFrame(search.cv_results_).to_csv(
        output_dir / "cross_validation.csv", index=False
    )

    results = {
        "rows": len(data),
        "columns": len(data.columns),
        "missing": int(data.isna().sum().sum()),
        "duplicates": int(data.duplicated().sum()),
        "counts": data["Loan_Approved"].value_counts().to_dict(),
        "train": len(y_train),
        "test": len(y_test),
        "baseline_train_accuracy": accuracy_score(
            y_train, baseline.predict(X_train)
        ),
        "baseline_test_accuracy": accuracy_score(y_test, baseline.predict(X_test)),
        "tuned_train_accuracy": accuracy_score(
            y_train, selected.predict(X_train)
        ),
        "tuned_test_accuracy": accuracy_score(y_test, prediction),
        "best_params": search.best_params_,
        "cv_approval_f1": search.best_score_,
        "confusion_matrix_rejected_approved": confusion_matrix(
            y_test, prediction, labels=[0, 1]
        ).tolist(),
        "classification_report": report,
        "scikit_learn_version": sklearn.__version__,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
