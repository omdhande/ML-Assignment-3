import os
import gc
import json
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision.datasets import CIFAR10
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    adjusted_rand_score,
    normalized_mutual_info_score
)

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROLL_NUMBER = "M26CSE014"
SEED = int("".join(ch for ch in ROLL_NUMBER if ch.isdigit()))

DATA_DIR = "./cifar10_data"
OUTPUT_DIR = "./Q4_results"

SAMPLES_PER_CLASS = 500
C_VALUES = [0.01, 1, 100]
KERNELS = ["linear", "poly", "rbf"]

# SVC's cache is per fit. A 2000 MB cache can cause the OS to kill
# the process on a machine with limited RAM.
SVC_CACHE_MB = 256

# Keep the clustering computation bounded on CPU/RAM.
KMEANS_BATCH_SIZE = 512
KMEANS_N_INIT = 3
KMEANS_MAX_ITER = 100

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def release_memory():
    gc.collect()


# ============================================================
# LOAD CIFAR-10
# ============================================================

def load_data():
    print("Loading CIFAR-10 dataset...", flush=True)

    train_dataset = CIFAR10(
        root=DATA_DIR, train=True, download=True
    )
    test_dataset = CIFAR10(
        root=DATA_DIR, train=False, download=True
    )

    X = train_dataset.data
    y = np.asarray(train_dataset.targets, dtype=np.int64)
    X_test = test_dataset.data
    y_test = np.asarray(test_dataset.targets, dtype=np.int64)

    print("Training dataset:", X.shape)
    print("Test dataset:", X_test.shape)

    return X, y, X_test, y_test


# ============================================================
# STRATIFIED SPLIT AND FIXED 5000-IMAGE TRAINING SUBSET
# ============================================================

def make_splits(y):
    indices = np.arange(len(y))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=5000,
        random_state=SEED,
        stratify=y
    )

    rng = np.random.default_rng(SEED)
    selected = []

    # Exactly 500 training examples per class.
    for class_id in range(10):
        class_positions = np.flatnonzero(y[train_indices] == class_id)
        chosen_positions = rng.choice(
            class_positions,
            size=SAMPLES_PER_CLASS,
            replace=False
        )
        selected.extend(train_indices[chosen_positions])

    selected = np.sort(np.asarray(selected, dtype=np.int64))

    print("\nTraining samples:", len(train_indices))
    print("Validation samples:", len(val_indices))
    print("Official test samples: 10000")
    print("\nFixed training subset:", (len(selected), 32, 32, 3))
    print("Samples per class:")
    print(pd.Series(y[selected]).value_counts().sort_index())

    return train_indices, val_indices, selected


# ============================================================
# REPRESENTATION: RAW FLATTENED RGB PIXELS
# ============================================================

def extract_representation(images):
    # Keep feature matrices float32 to reduce RAM.
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def prepare_features(X, y, X_test, y_test, val_indices, selected):
    print("\nExtracting representations...", flush=True)

    X_train_features = extract_representation(X[selected])
    y_train = y[selected].copy()

    X_val_features = extract_representation(X[val_indices])
    y_val = y[val_indices].copy()

    X_test_features = extract_representation(X_test)

    print("Train features:", X_train_features.shape)
    print("Validation features:", X_val_features.shape)
    print("Test features:", X_test_features.shape)

    print("\nScaling features...", flush=True)
    scaler = StandardScaler(copy=False)

    X_train_features = scaler.fit_transform(
        X_train_features
    ).astype(np.float32, copy=False)

    X_val_features = scaler.transform(
        X_val_features
    ).astype(np.float32, copy=False)

    X_test_features = scaler.transform(
        X_test_features
    ).astype(np.float32, copy=False)

    return (
        X_train_features, y_train,
        X_val_features, y_val,
        X_test_features, y_test.copy(),
        scaler
    )


# ============================================================
# SVM FACTORY
# ============================================================

def make_svm(kernel, C):
    return SVC(
        C=float(C),
        kernel=kernel,
        degree=3,
        gamma="scale",
        coef0=1,
        decision_function_shape="ovo",
        cache_size=SVC_CACHE_MB,
        tol=1e-3
    )


# ============================================================
# QUESTION 4(a): SVM EXPERIMENTS
# Train one model at a time. Do not keep all nine SVMs in RAM.
# ============================================================

def run_svm_experiments(
    X_train, y_train, X_val, y_val
):
    print("\n" + "=" * 60)
    print("QUESTION 4(a): SVM EXPERIMENTS")
    print("=" * 60)

    results = []
    best_validation_accuracy = -1.0
    best_kernel = None
    best_C = None

    for kernel in KERNELS:
        for C in C_VALUES:
            print("\nTraining SVM:")
            print("Kernel:", kernel)
            print("C:", C, flush=True)

            model = make_svm(kernel, C)
            model.fit(X_train, y_train)

            train_predictions = model.predict(X_train)
            val_predictions = model.predict(X_val)

            train_accuracy = accuracy_score(
                y_train, train_predictions
            )
            val_accuracy = accuracy_score(
                y_val, val_predictions
            )
            support_count = len(model.support_)
            support_fraction = support_count / len(y_train)

            row = {
                "Kernel": kernel,
                "C": float(C),
                "Training Accuracy": float(train_accuracy),
                "Validation Accuracy": float(val_accuracy),
                "Support Vector Fraction": float(support_fraction),
                "Number of Support Vectors": int(support_count)
            }
            results.append(row)

            print("Training accuracy:", round(train_accuracy, 4))
            print("Validation accuracy:", round(val_accuracy, 4))
            print("Support vector fraction:", round(support_fraction, 4))
            print("Number of support vectors:", support_count)

            if val_accuracy > best_validation_accuracy:
                best_validation_accuracy = val_accuracy
                best_kernel = kernel
                best_C = float(C)

            # Critical: discard this SVM before fitting the next one.
            del model, train_predictions, val_predictions
            release_memory()

            pd.DataFrame(results).to_csv(
                os.path.join(OUTPUT_DIR, "svm_results_progress.csv"),
                index=False
            )

    results_df = pd.DataFrame(results).sort_values(
        "Validation Accuracy", ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        os.path.join(OUTPUT_DIR, "svm_results.csv"),
        index=False
    )

    print("\nSVM RESULTS TABLE")
    print(results_df.to_string(index=False))

    print("\nBEST SVM PARAMETERS")
    print("Kernel:", best_kernel)
    print("C:", best_C)
    print("Validation accuracy:", best_validation_accuracy)

    return results_df, best_kernel, best_C


def plot_svm_results(results_df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for kernel in KERNELS:
        subset = results_df[
            results_df["Kernel"] == kernel
        ].sort_values("C")

        axes[0].plot(
            subset["C"],
            subset["Validation Accuracy"],
            marker="o",
            label=kernel
        )
        axes[1].plot(
            subset["C"],
            subset["Support Vector Fraction"],
            marker="o",
            label=kernel
        )

    axes[0].set_xscale("log")
    axes[0].set_xlabel("C")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("SVM Validation Accuracy vs C")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_xscale("log")
    axes[1].set_xlabel("C")
    axes[1].set_ylabel("Support vector fraction")
    axes[1].set_title("Support Vector Fraction vs C")
    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTPUT_DIR, "svm_parameter_comparison.png"),
        dpi=180
    )
    plt.close(fig)


# ============================================================
# REFIT ONLY THE BEST SVM, THEN OFFICIAL TEST EVALUATION
# ============================================================

def evaluate_best_svm(
    X_train, y_train, X_test, y_test, best_kernel, best_C
):
    print("\nRefitting selected SVM on fixed training subset...", flush=True)

    best_model = make_svm(best_kernel, best_C)
    best_model.fit(X_train, y_train)

    print("Evaluating selected SVM on official test set...", flush=True)
    test_predictions = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)

    print("Final Test Accuracy:", test_accuracy)

    cm = confusion_matrix(
        y_test, test_predictions, labels=np.arange(10)
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("SVM Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTPUT_DIR, "svm_confusion_matrix.png"),
        dpi=180
    )
    plt.close(fig)

    return best_model, test_predictions, test_accuracy, cm


# ============================================================
# QUESTION 4(b): DIFFICULT CLASS PAIRS
# ============================================================

def run_difficult_pairs(
    cm, X_train, y_train, X_test, y_test,
    best_kernel, best_C, scaler
):
    print("\n" + "=" * 60)
    print("QUESTION 4(b): DIFFICULT CLASS PAIRS")
    print("=" * 60)

    pair_errors = []

    for i in range(10):
        for j in range(i + 1, 10):
            errors = int(cm[i, j] + cm[j, i])
            pair_errors.append((i, j, errors))

    pair_errors.sort(key=lambda item: item[2], reverse=True)
    difficult_pairs = pair_errors[:3]

    print("\nThree most difficult class pairs:")
    for i, j, errors in difficult_pairs:
        print(
            CLASS_NAMES[i], "<->", CLASS_NAMES[j],
            "| Misclassifications:", errors
        )

    for pair_number, (class_a, class_b, errors) in enumerate(
        difficult_pairs, start=1
    ):
        print("\n" + "-" * 60)
        print(
            "PAIR", pair_number, ":",
            CLASS_NAMES[class_a], "vs", CLASS_NAMES[class_b]
        )

        train_mask = (y_train == class_a) | (y_train == class_b)
        X_pair_train = X_train[train_mask]
        y_pair_train = y_train[train_mask]

        pair_model = make_svm(best_kernel, best_C)
        pair_model.fit(X_pair_train, y_pair_train)

        support_indices = pair_model.support_
        support_vectors = X_pair_train[support_indices]
        support_labels = y_pair_train[support_indices]

        print("Number of support vectors:", len(support_indices))
        print(
            "Support vectors of", CLASS_NAMES[class_a], ":",
            int(np.sum(support_labels == class_a))
        )
        print(
            "Support vectors of", CLASS_NAMES[class_b], ":",
            int(np.sum(support_labels == class_b))
        )

        test_mask = (y_test == class_a) | (y_test == class_b)
        X_pair_test = X_test[test_mask]
        y_pair_test = y_test[test_mask]

        decision_scores = pair_model.decision_function(X_pair_test)
        nearest_indices = np.argsort(np.abs(decision_scores))[:5]

        pair_details = []
        print("\nFive test examples closest to decision boundary:")

        for idx in nearest_indices:
            actual = int(y_pair_test[idx])
            predicted = int(
                pair_model.predict(X_pair_test[idx:idx + 1])[0]
            )
            score = float(decision_scores[idx])

            pair_details.append({
                "Actual": CLASS_NAMES[actual],
                "Predicted": CLASS_NAMES[predicted],
                "Decision Score": score,
                "Correct": bool(actual == predicted)
            })

            print(
                "Actual:", CLASS_NAMES[actual],
                "| Predicted:", CLASS_NAMES[predicted],
                "| Score:", score,
                "| Correct:", actual == predicted
            )

        pd.DataFrame(pair_details).to_csv(
            os.path.join(
                OUTPUT_DIR,
                f"difficult_pair_{pair_number}_test_examples.csv"
            ),
            index=False
        )

        # Plot closest-to-boundary official test images.
        original_test_indices = np.flatnonzero(test_mask)
        fig, axes = plt.subplots(1, len(nearest_indices), figsize=(14, 3))

        if len(nearest_indices) == 1:
            axes = [axes]

        for k, idx in enumerate(nearest_indices):
            image_index = original_test_indices[idx]
            axes[k].imshow(X_test_images_global[image_index])
            axes[k].set_title(
                f"Actual: {CLASS_NAMES[y_test[image_index]]}\n"
                f"Score: {decision_scores[idx]:.3f}"
            )
            axes[k].axis("off")

        fig.suptitle(
            CLASS_NAMES[class_a] + " vs " + CLASS_NAMES[class_b]
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(
                OUTPUT_DIR, f"difficult_pair_{pair_number}_images.png"
            ),
            dpi=180
        )
        plt.close(fig)

        # Plot up to five support vectors, handling fewer than five safely.
        number_to_show = min(5, len(support_vectors))
        fig, axes = plt.subplots(
            1, number_to_show, figsize=(3 * number_to_show, 3)
        )
        if number_to_show == 1:
            axes = [axes]

        for k in range(number_to_show):
            # Undo StandardScaler to reconstruct the raw RGB image.
            image = (
                support_vectors[k] * scaler.scale_ + scaler.mean_
            )
            image = np.clip(
                image.reshape(32, 32, 3) * 255.0, 0, 255
            ).astype(np.uint8)

            axes[k].imshow(image)
            axes[k].set_title(CLASS_NAMES[support_labels[k]])
            axes[k].axis("off")

        fig.suptitle(
            "Training Support Vectors: "
            + CLASS_NAMES[class_a] + " vs " + CLASS_NAMES[class_b]
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(
                OUTPUT_DIR,
                f"difficult_pair_{pair_number}_support_vectors.png"
            ),
            dpi=180
        )
        plt.close(fig)

        del pair_model, X_pair_train, X_pair_test, support_vectors
        release_memory()


# ============================================================
# QUESTION 4(c): K-MEANS CLUSTERING
# MiniBatchKMeans uses the K-Means objective with bounded memory.
# Labels are not supplied to fit().
# ============================================================

def run_kmeans(X_train, X_val, X_test, y_test):
    print("\n" + "=" * 60)
    print("QUESTION 4(c): K-MEANS CLUSTERING")
    print("=" * 60)

    X_clustering = np.concatenate(
        [X_train, X_val], axis=0
    ).astype(np.float32, copy=False)

    print(
        "Clustering training + validation representations:",
        X_clustering.shape
    )

    kmeans = MiniBatchKMeans(
        n_clusters=10,
        random_state=SEED,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER,
        batch_size=KMEANS_BATCH_SIZE,
        reassignment_ratio=0.01
    )

    kmeans.fit(X_clustering)
    print("\nK-Means fitted successfully.")

    del X_clustering
    release_memory()

    cluster_predictions = kmeans.predict(X_test)

    ari = adjusted_rand_score(y_test, cluster_predictions)
    nmi = normalized_mutual_info_score(y_test, cluster_predictions)

    print("\nCLUSTERING RESULTS")
    print("Adjusted Rand Index (ARI):", ari)
    print("Normalized Mutual Information (NMI):", nmi)

    contingency = pd.crosstab(
        pd.Series(cluster_predictions, name="Cluster"),
        pd.Series(y_test, name="Actual Class")
    ).reindex(columns=np.arange(10), fill_value=0)
    contingency.columns = CLASS_NAMES

    print("\nCLUSTER-TO-CLASS CONTINGENCY TABLE")
    print(contingency)

    contingency.to_csv(
        os.path.join(OUTPUT_DIR, "cluster_contingency_table.csv")
    )

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(
        contingency,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        ax=ax
    )
    ax.set_title("K-Means Cluster vs Actual CIFAR-10 Class")
    ax.set_xlabel("Actual Class")
    ax.set_ylabel("Cluster")
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTPUT_DIR, "cluster_contingency_heatmap.png"),
        dpi=180
    )
    plt.close(fig)

    del kmeans, cluster_predictions, contingency
    release_memory()

    return float(ari), float(nmi)


# ============================================================
# MAIN
# ============================================================

# Used only for plotting original images in Q4(b).
X_test_images_global = None


def main():
    global X_test_images_global

    set_seed(SEED)

    print("Seed from roll number:", SEED)
    print("SVC kernel cache:", SVC_CACHE_MB, "MB")

    X, y, X_test_raw, y_test = load_data()
    X_test_images_global = X_test_raw

    train_indices, val_indices, selected = make_splits(y)

    (
        X_train_features, y_train,
        X_val_features, y_val,
        X_test_features, y_test,
        scaler
    ) = prepare_features(
        X, y, X_test_raw, y_test, val_indices, selected
    )

    # Release large raw training image array after feature extraction.
    del X
    release_memory()

    results_df, best_kernel, best_C = run_svm_experiments(
        X_train_features, y_train,
        X_val_features, y_val
    )

    plot_svm_results(results_df)

    best_model, test_predictions, test_accuracy, cm = evaluate_best_svm(
        X_train_features, y_train,
        X_test_features, y_test,
        best_kernel, best_C
    )

    best_result = results_df[
        (results_df["Kernel"] == best_kernel) &
        (results_df["C"] == best_C)
    ].iloc[0]

    run_difficult_pairs(
        cm,
        X_train_features, y_train,
        X_test_features, y_test,
        best_kernel, best_C, scaler
    )

    ari, nmi = run_kmeans(
        X_train_features,
        X_val_features,
        X_test_features,
        y_test
    )

    comparison = pd.DataFrame({
        "Method": ["SVM Classification", "K-Means Clustering"],
        "Metric": ["Test Accuracy", "ARI / NMI"],
        "Result": [test_accuracy, f"{ari:.4f} / {nmi:.4f}"]
    })

    print("\nFINAL COMPARISON")
    print(comparison.to_string(index=False))
    comparison.to_csv(
        os.path.join(OUTPUT_DIR, "final_comparison.csv"),
        index=False
    )

    final_results = {
        "seed": SEED,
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
        "representation": "Raw flattened RGB pixels",
        "svm_cache_size_mb": SVC_CACHE_MB,
        "clustering_algorithm": "MiniBatchKMeans"
    }

    with open(
        os.path.join(OUTPUT_DIR, "final_results.json"), "w"
    ) as file:
        json.dump(final_results, file, indent=4)

    np.savez_compressed(
        os.path.join(OUTPUT_DIR, "split_and_configuration.npz"),
        train_indices=train_indices,
        val_indices=val_indices,
        selected_indices=selected,
        seed=SEED
    )

    # Save selected model separately.
    import joblib
    joblib.dump(
        best_model,
        os.path.join(OUTPUT_DIR, "best_svm.joblib"),
        compress=3
    )

    print("\n" + "=" * 60)
    print("QUESTION 4 COMPLETED")
    print("=" * 60)
    print("All results saved in:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
