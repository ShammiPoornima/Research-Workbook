
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare real-data splits and evaluate a baseline classifier."
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="Path to the input CSV file",
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Directory where the splits will be saved",
    )

    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load the dataset
    print("Loading dataset...")
    df = pd.read_csv(csv_path)

    print("Original shape:", df.shape)

    # 2. Validate the target column
    if "Class" not in df.columns:
        raise ValueError(
            "Expected a 'Class' column containing the fraud labels."
        )

    if df["Class"].isna().any():
        raise ValueError(
            "The target column contains missing values."
        )

    unexpected_labels = set(df["Class"].unique()) - {0, 1}

    if unexpected_labels:
        raise ValueError(
            f"Unexpected target labels: {unexpected_labels}"
        )

    # 3. Remove duplicate rows
    duplicates = int(df.duplicated().sum())

    print("Duplicate rows found:", duplicates)

    df = df.drop_duplicates().reset_index(drop=True)

    print("Shape after deduplication:", df.shape)

    # Keep the fraud labels for stratified splitting.
    y = df["Class"].astype(int)
    X = df.drop(columns=["Class"])

    # 4. Create a 50% / 30% / 20% split.
    # First, reserve 20% for the test set.
    X_remaining, X_test, y_remaining, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Of the original dataset, the remaining data is 80%.
    # 37.5% of that remainder is 30% of the original dataset.
    X_target, X_reference, y_target, y_reference = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.375,
        random_state=42,
        stratify=y_remaining,
    )

    splits = {
        "target_train": (X_target, y_target),
        "reference": (X_reference, y_reference),
        "test": (X_test, y_test),
    }

    # Save each split as a CSV, including its target label.
    for name, (features, labels) in splits.items():
        split_df = features.copy()
        split_df["Class"] = labels.to_numpy()

        split_path = out_dir / f"{name}.csv"
        split_df.to_csv(split_path, index=False)

    # 5. Print the split summary.
    summary = []

    for name, (_, labels) in splits.items():
        summary.append(
            {
                "split": name,
                "rows": len(labels),
                "fraud_rows": int(labels.sum()),
                "fraud_percentage": round(
                    100 * labels.mean(), 5
                ),
            }
        )

    summary_df = pd.DataFrame(summary)

    print("\nSplit summary:")
    print(summary_df.to_string(index=False))

    print("\nTotal rows across splits:", sum(
        len(labels) for _, labels in splits.values()
    ))

    # 6. Train a real-data baseline classifier.
    # Fit preprocessing and the classifier using target_train only.
    # The held-out test split is used for final evaluation.
    X_train = X_target.copy()
    X_holdout = X_test.copy()

    numeric_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="median"),
                        ),
                        (
                            "scaler",
                            StandardScaler(),
                        ),
                    ]
                ),
                numeric_columns,
            )
        ],
        remainder="drop",
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    print("\nTraining real-data baseline classifier...")

    model.fit(X_train, y_target)

    probabilities = model.predict_proba(X_holdout)[:, 1]

    auprc = average_precision_score(
        y_test, probabilities
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    precision, recall, thresholds = precision_recall_curve(
        y_test, probabilities
    )

    # Each threshold corresponds to precision[i] and recall[i].
    valid_indices = np.where(precision[:-1] >= 0.80)[0]

    if len(valid_indices) > 0:
        best_index = valid_indices[
            np.argmax(recall[:-1][valid_indices])
        ]

        recall_at_precision = recall[best_index]
        selected_threshold = thresholds[best_index]

        print(
            "Recall at precision >= 0.80:",
            round(float(recall_at_precision), 6),
        )

        print(
            "Selected probability threshold:",
            round(float(selected_threshold), 6),
        )
    else:
        print(
            "Recall at precision >= 0.80: "
            "Not available; no threshold achieved the requirement."
        )

    print("\nBaseline metrics:")
    print(f"AUPRC: {auprc:.6f}")
    print(f"ROC-AUC: {roc_auc:.6f}")

    print("\nSaved split files:")
    for name in splits:
        print(out_dir / f"{name}.csv")

    print("\nData preparation and baseline evaluation completed.")


if __name__ == "__main__":
    main()
