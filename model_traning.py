import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# LOAD DATA
# =====================================================

print("Loading training dataset...")

training_df = pd.read_csv(
    "ticket_training_dataset.csv"
)

embeddings = np.load(
    "ticket_embeddings.npy"
)

training_indices = np.load(
    "training_indices.npy"
)

# =====================================================
# BUILD TRAINING MATRIX
# =====================================================

X = embeddings[training_indices]

y = training_df["cluster_label"].values

print("\nDataset Info")
print("X Shape :", X.shape)
print("y Shape :", y.shape)
print("Classes :", len(np.unique(y)))

# Safety check
assert len(X) == len(y)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

print("\nCreating train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Train Size :", len(X_train))
print("Test Size  :", len(X_test))

# =====================================================
# TRAIN LINEARSVC
# =====================================================

print("\nTraining LinearSVC...")

classifier = LinearSVC(
    C=1.0,
    random_state=42
)

classifier.fit(
    X_train,
    y_train
)

print("Training Complete")

# =====================================================
# EVALUATION
# =====================================================

print("\nEvaluating...")

predictions = classifier.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:")
print(round(accuracy, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)

# =====================================================
# SAVE MODEL
# =====================================================

joblib.dump(
    classifier,
    "linear_svc_ticket_classifier.pkl"
)

print("\nSaved:")
print("linear_svc_ticket_classifier.pkl")

# =====================================================
# SAVE LABELS
# =====================================================

labels = sorted(training_df["cluster_label"].unique())

joblib.dump(
    labels,
    "ticket_labels.pkl"
)

print("ticket_labels.pkl")

print(
    training_df["cluster_label"]
    .value_counts()
    .sort_values()
)



print("\nDone.")