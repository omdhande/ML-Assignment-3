
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision.datasets import CIFAR10

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    adjusted_rand_score,
    normalized_mutual_info_score
)

from sklearn.metrics import pair_confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 26014

DATA_DIR = "./cifar10_data"
OUTPUT_DIR = "./Q4_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

C_VALUES = [0.01, 1, 100]

KERNELS = ["linear", "poly", "rbf"]

# Fixed stratified subset: 500 images per class
SAMPLES_PER_CLASS = 500

np.random.seed(SEED)


# ============================================================
# LOAD CIFAR-10 DATASET
# ============================================================

print("Loading CIFAR-10 dataset...")

train_dataset = CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True
)

test_dataset = CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True
)

X = train_dataset.data
y = np.array(train_dataset.targets)

X_test = test_dataset.data
y_test = np.array(test_dataset.targets)

print("Training dataset:", X.shape)
print("Test dataset:", X_test.shape)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

indices = np.arange(len(y))

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.10,
    random_state=SEED,
    stratify=y
)

X_train_raw = X[train_indices]
y_train = y[train_indices]

X_val_raw = X[val_indices]
y_val = y[val_indices]

print("\nTraining samples:", len(y_train))
print("Validation samples:", len(y_val))
print("Official test samples:", len(y_test))


# ============================================================
# FIXED STRATIFIED SUBSET
# ============================================================

rng = np.random.default_rng(SEED)

selected_indices = []

for class_id in range(10):

    class_indices = np.where(y_train == class_id)[0]

    chosen = rng.choice(
        class_indices,
        size=SAMPLES_PER_CLASS,
        replace=False
    )

    selected_indices.extend(chosen)

selected_indices = np.array(selected_indices)

# Keep a fixed order
selected_indices.sort()

X_train_raw = X_train_raw[selected_indices]
y_train = y_train[selected_indices]

print("\nFixed training subset:", X_train_raw.shape)

print("Samples per class:")
print(pd.Series(y_train).value_counts().sort_index())


# ============================================================
# REPRESENTATION
# Raw flattened RGB pixels
# Replace this function if reusing the Q3 autoencoder encoder.
# ============================================================

def extract_representation(images):

    features = images.reshape(
        images.shape[0],
        -1
    )

    return features.astype(np.float32) / 255.0


print("\nExtracting representations...")

X_train_features = extract_representation(X_train_raw)
X_val_features = extract_representation(X_val_raw)
X_test_features = extract_representation(X_test)

print("Train features:", X_train_features.shape)
print("Validation features:", X_val_features.shape)
print("Test features:", X_test_features.shape)


# ============================================================
# FEATURE SCALING
# Fit only on the fixed training subset
# ============================================================

scaler = StandardScaler()

X_train_features = scaler.fit_transform(
    X_train_features
).astype(np.float32)

X_val_features = scaler.transform(
    X_val_features
).astype(np.float32)

X_test_features = scaler.transform(
    X_test_features
).astype(np.float32)


# ============================================================
# QUESTION 4(a)
# SVM KERNEL AND C EXPERIMENTS
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 4(a): SVM EXPERIMENTS")
print("=" * 60)

results = []

trained_models = {}

for kernel in KERNELS:

    for C in C_VALUES:

        print("\nTraining SVM:")
        print("Kernel:", kernel)
        print("C:", C)

        model = SVC(
            C=C,
            kernel=kernel,
            degree=3,
            gamma="scale",
            coef0=1,
            decision_function_shape="ovo",
            cache_size=2000
        )

        model.fit(
            X_train_features,
            y_train
        )

        train_predictions = model.predict(
            X_train_features
        )

        val_predictions = model.predict(
            X_val_features
        )

        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        val_accuracy = accuracy_score(
            y_val,
            val_predictions
        )

        support_vector_fraction = (
            len(model.support_) / len(y_train)
        )

        result = {
            "Kernel": kernel,
            "C": C,
            "Training Accuracy": train_accuracy,
            "Validation Accuracy": val_accuracy,
            "Support Vector Fraction": support_vector_fraction,
            "Number of Support Vectors": len(model.support_)
        }

        results.append(result)

        trained_models[(kernel, C)] = model

        print("Training accuracy:", train_accuracy)
        print("Validation accuracy:", val_accuracy)
        print("Support vector fraction:", support_vector_fraction)


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Validation Accuracy",
    ascending=False
)

print("\nSVM RESULTS TABLE")
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR + "/svm_results.csv",
    index=False
)


# ============================================================
# SELECT BEST MODEL USING VALIDATION ACCURACY
# ============================================================

best_result = results_df.iloc[0]

best_kernel = best_result["Kernel"]
best_C = best_result["C"]

best_model = trained_models[
    (best_kernel, best_C)
]

print("\nBEST SVM MODEL")
print("Kernel:", best_kernel)
print("C:", best_C)
print(
    "Validation accuracy:",
    best_result["Validation Accuracy"]
)


# ============================================================
# PLOT 1: VALIDATION ACCURACY VS C
# ============================================================

plt.figure(figsize=(9, 6))

for kernel in KERNELS:

    subset = results_df[
        results_df["Kernel"] == kernel
    ].sort_values("C")

    plt.plot(
        subset["C"],
        subset["Validation Accuracy"],
        marker="o",
        label=kernel
    )

plt.xscale("log")

plt.xlabel("C")
plt.ylabel("Validation Accuracy")

plt.title("SVM Validation Accuracy vs C")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR + "/validation_accuracy.png",
    dpi=300
)

plt.show()


# ============================================================
# PLOT 2: SUPPORT VECTOR FRACTION VS C
# ============================================================

plt.figure(figsize=(9, 6))

for kernel in KERNELS:

    subset = results_df[
        results_df["Kernel"] == kernel
    ].sort_values("C")

    plt.plot(
        subset["C"],
        subset["Support Vector Fraction"],
        marker="o",
        label=kernel
    )

plt.xscale("log")

plt.xlabel("C")
plt.ylabel("Support Vector Fraction")

plt.title("Support Vector Fraction vs C")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR + "/support_vector_fraction.png",
    dpi=300
)

plt.show()


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\nEvaluating selected SVM on official test set...")

test_predictions = best_model.predict(
    X_test_features
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("Final Test Accuracy:", test_accuracy)

cm = confusion_matrix(
    y_test,
    test_predictions
)

plt.figure(figsize=(11, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.title("SVM Test Confusion Matrix")

plt.savefig(
    OUTPUT_DIR + "/svm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# QUESTION 4(b)
# IDENTIFY DIFFICULT CLASS PAIRS
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 4(b): DIFFICULT CLASS PAIRS")
print("=" * 60)


# Find pairs with maximum mutual confusion

pair_errors = []

for i in range(10):

    for j in range(i + 1, 10):

        error_ij = cm[i, j]
        error_ji = cm[j, i]

        total_pair_errors = error_ij + error_ji

        pair_errors.append(
            (i, j, total_pair_errors)
        )

pair_errors.sort(
    key=lambda x: x[2],
    reverse=True
)

difficult_pairs = pair_errors[:3]

print("\nThree most difficult class pairs:")

for i, j, errors in difficult_pairs:

    print(
        CLASS_NAMES[i],
        "<->",
        CLASS_NAMES[j],
        "| Misclassifications:",
        errors
    )


# ============================================================
# ANALYSE EACH DIFFICULT CLASS PAIR
# ============================================================

for pair_number, (class_a, class_b, errors) in enumerate(
    difficult_pairs,
    start=1
):

    print("\n" + "-" * 60)

    print(
        "PAIR",
        pair_number,
        ":",
        CLASS_NAMES[class_a],
        "vs",
        CLASS_NAMES[class_b]
    )

    # Select training samples belonging to these classes

    train_mask = (
        (y_train == class_a) |
        (y_train == class_b)
    )

    X_pair_train = X_train_features[train_mask]

    y_pair_train = y_train[train_mask]

    # Binary SVM using the selected best parameters

    pair_model = SVC(
        C=best_C,
        kernel=best_kernel,
        degree=3,
        gamma="scale",
        coef0=1,
        cache_size=2000
    )

    pair_model.fit(
        X_pair_train,
        y_pair_train
    )

    # Training support vectors

    support_indices = pair_model.support_

    support_vectors = X_pair_train[
        support_indices
    ]

    support_labels = y_pair_train[
        support_indices
    ]

    print(
        "Number of support vectors:",
        len(support_indices)
    )

    print(
        "Support vectors of",
        CLASS_NAMES[class_a],
        ":",
        np.sum(support_labels == class_a)
    )

    print(
        "Support vectors of",
        CLASS_NAMES[class_b],
        ":",
        np.sum(support_labels == class_b)
    )

    # Select official test samples belonging to this pair

    test_mask = (
        (y_test == class_a) |
        (y_test == class_b)
    )

    X_pair_test = X_test_features[test_mask]

    y_pair_test = y_test[test_mask]

    # Decision scores

    decision_scores = pair_model.decision_function(
        X_pair_test
    )

    # Closest samples have the smallest absolute decision score

    nearest_indices = np.argsort(
        np.abs(decision_scores)
    )[:5]

    print("\nFive test examples closest to decision boundary:")

    pair_details = []

    for idx in nearest_indices:

        actual = y_pair_test[idx]

        predicted = pair_model.predict(
            X_pair_test[idx:idx + 1]
        )[0]

        score = decision_scores[idx]

        pair_details.append({
            "Actual": CLASS_NAMES[actual],
            "Predicted": CLASS_NAMES[predicted],
            "Decision Score": float(score),
            "Correct": bool(actual == predicted)
        })

        print(
            "Actual:", CLASS_NAMES[actual],
            "| Predicted:", CLASS_NAMES[predicted],
            "| Score:", score,
            "| Correct:", actual == predicted
        )

    pair_df = pd.DataFrame(pair_details)

    pair_df.to_csv(
        OUTPUT_DIR +
        f"/difficult_pair_{pair_number}_test_examples.csv",
        index=False
    )

    # Display selected test images

    original_test_indices = np.where(test_mask)[0]

    fig, axes = plt.subplots(
        1, 5,
        figsize=(15, 4)
    )

    for k, idx in enumerate(nearest_indices):

        image_index = original_test_indices[idx]

        axes[k].imshow(X_test[image_index])

        axes[k].set_title(
            "Actual: " +
            CLASS_NAMES[y_test[image_index]] +
            "\nScore: " +
            f"{decision_scores[idx]:.3f}"
        )

        axes[k].axis("off")

    plt.suptitle(
        CLASS_NAMES[class_a] +
        " vs " +
        CLASS_NAMES[class_b]
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR +
        f"/difficult_pair_{pair_number}_images.png",
        dpi=300
    )

    plt.show()

    # Display support vector images

    fig, axes = plt.subplots(
        1, 5,
        figsize=(15, 4)
    )

    for k in range(5):

        # Reconstruct the RGB image from its raw-pixel representation
        image = (
            support_vectors[k] *
            scaler.scale_ +
            scaler.mean_
        )

        image = np.clip(
            image.reshape(32, 32, 3) * 255,
            0,
            255
        ).astype(np.uint8)

        axes[k].imshow(image)

        axes[k].set_title(
            CLASS_NAMES[support_labels[k]]
        )

        axes[k].axis("off")

    plt.suptitle(
        "Training Support Vectors: " +
        CLASS_NAMES[class_a] +
        " vs " +
        CLASS_NAMES[class_b]
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR +
        f"/difficult_pair_{pair_number}_support_vectors.png",
        dpi=300
    )

    plt.show()


# ============================================================
# QUESTION 4(c)
# K-MEANS CLUSTERING
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 4(c): K-MEANS CLUSTERING")
print("=" * 60)


# Use training and validation representations only.
# No labels are passed to KMeans.

X_clustering = np.concatenate(
    [
        X_train_features,
        X_val_features
    ],
    axis=0
)

print(
    "Clustering training + validation representations:",
    X_clustering.shape
)


# ============================================================
# FIT K-MEANS
# ============================================================

kmeans = KMeans(
    n_clusters=10,
    random_state=SEED,
    n_init=10,
    max_iter=300
)

kmeans.fit(X_clustering)

print("\nK-Means fitted successfully.")


# ============================================================
# ASSIGN TEST SAMPLES TO CLUSTERS
# ============================================================

cluster_predictions = kmeans.predict(
    X_test_features
)


# ============================================================
# EVALUATION USING TEST LABELS
# Labels are used ONLY after cluster assignment.
# ============================================================

ari = adjusted_rand_score(
    y_test,
    cluster_predictions
)

nmi = normalized_mutual_info_score(
    y_test,
    cluster_predictions
)

print("\nCLUSTERING RESULTS")

print("Adjusted Rand Index (ARI):", ari)

print("Normalized Mutual Information (NMI):", nmi)


# ============================================================
# CONTINGENCY TABLE
# ============================================================

contingency = pd.crosstab(
    pd.Series(
        cluster_predictions,
        name="Cluster"
    ),
    pd.Series(
        y_test,
        name="Actual Class"
    )
)

contingency.columns = CLASS_NAMES

print("\nCLUSTER-TO-CLASS CONTINGENCY TABLE")

print(contingency)

contingency.to_csv(
    OUTPUT_DIR + "/cluster_contingency_table.csv"
)


# ============================================================
# CONTINGENCY TABLE HEATMAP
# ============================================================

plt.figure(figsize=(12, 8))

sns.heatmap(
    contingency,
    annot=True,
    fmt="d",
    cmap="YlGnBu"
)

plt.title("K-Means Cluster vs Actual CIFAR-10 Class")

plt.xlabel("Actual Class")
plt.ylabel("Cluster")

plt.savefig(
    OUTPUT_DIR + "/cluster_contingency_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# QUANTITATIVE COMPARISON
# SVM CLASSIFICATION VS CLUSTERING
# ============================================================

comparison = pd.DataFrame({
    "Method": [
        "SVM Classification",
        "K-Means Clustering"
    ],

    "Metric": [
        "Test Accuracy",
        "ARI / NMI"
    ],

    "Result": [
        test_accuracy,
        f"{ari:.4f} / {nmi:.4f}"
    ]
})

print("\nFINAL COMPARISON")

print(comparison.to_string(index=False))


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

final_results = {
    "best_kernel": best_kernel,
    "best_C": float(best_C),
    "best_validation_accuracy": float(
        best_result["Validation Accuracy"]
    ),
    "test_accuracy": float(test_accuracy),
    "support_vector_fraction": float(
        best_result["Support Vector Fraction"]
    ),
    "ARI": float(ari),
    "NMI": float(nmi),
    "training_subset_size": int(len(y_train)),
    "validation_size": int(len(y_val)),
    "test_size": int(len(y_test)),
    "representation": "Raw flattened RGB pixels"
}

with open(
    OUTPUT_DIR + "/final_results.json",
    "w"
) as f:

    json.dump(
        final_results,
        f,
        indent=4
    )


# ============================================================
# SAVE SPLIT AND CONFIGURATION
# ============================================================

np.savez_compressed(
    OUTPUT_DIR + "/split_and_configuration.npz",
    train_indices=train_indices[selected_indices],
    val_indices=val_indices,
    selected_indices=selected_indices,
    seed=SEED
)


print("\n" + "=" * 60)
print("QUESTION 4 COMPLETED")
print("=" * 60)

print("All results saved in:", OUTPUT_DIR)
print("Check the CSV files, plots and final_results.json")
