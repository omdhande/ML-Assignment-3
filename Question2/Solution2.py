"""
CIFAR-10 Assignment 3 — Question 2 (a), (b), and (c)

Experiments
-----------
Q2(a): Train one CNN and one MLP on clean CIFAR-10.
Q2(b): Apply one fixed permutation to the 32x32 spatial positions of every
       image. This preserves the pixel values (per channel) but disrupts
       their spatial arrangement. Retrain both models on the permuted data.
Q2(c): Set the central 8x8 patch to black in every image. Retrain both models
       on this occluded training data and evaluate on equivalently occluded
       validation/test data.

The official CIFAR-10 test set is used only for final evaluation.
The 50,000 official training images are split into 45,000 train and 5,000
validation images, stratified by class.

Run:
    python q2_cifar10.py

Optional:
    python q2_cifar10.py --epochs 10 --batch-size 128
    python q2_cifar10.py --epochs 5 --batch-size 64 --data-dir ./data

Required packages:
    pip install torch torchvision scikit-learn matplotlib numpy
"""

import argparse
import copy
import csv
import os
import random
import time

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10
from sklearn.model_selection import train_test_split


# ------------------------------------------------------------
# 1. Reproducibility and assignment setup
# ------------------------------------------------------------

ROLL_NUMBER = "M26CSE014"
SEED = int("".join(ch for ch in ROLL_NUMBER if ch.isdigit()))

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Standard CIFAR-10 channel-wise normalization constants.
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------
# 2. Models
# ------------------------------------------------------------

class MLP(nn.Module):
    """Fully connected network; it receives flattened 32x32 RGB images."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32 * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.network(x)


class CNN(nn.Module):
    """Small convolutional network for 32x32 RGB CIFAR-10 images."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.20),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.30)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.40),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------
# 3. Data transformations
# ------------------------------------------------------------

def make_fixed_pixel_permutation(seed):
    """
    One fixed permutation of the 1024 spatial positions.
    The same permutation is used for every image and every RGB channel.
    Therefore, no pixel values are removed; only their locations change.
    """
    rng = np.random.default_rng(seed + 200)
    return rng.permutation(32 * 32)


def apply_spatial_permutation(images, permutation):
    # images: N x 32 x 32 x 3
    n = images.shape[0]
    flat = images.reshape(n, 32 * 32, 3)
    changed = flat[:, permutation, :]
    return changed.reshape(n, 32, 32, 3)


def apply_central_occlusion(images):
    """
    Replace rows 12..19 and columns 12..19 with black pixels.
    This is the same fixed 8x8 occlusion for train, validation, and test.
    """
    changed = images.copy()
    changed[:, 12:20, 12:20, :] = 0
    return changed


def normalize_images(images):
    images = images.astype(np.float32) / 255.0
    images = (images - CIFAR_MEAN.reshape(1, 1, 1, 3)) / CIFAR_STD.reshape(1, 1, 1, 3)
    # Convert NHWC to NCHW for PyTorch.
    return np.transpose(images, (0, 3, 1, 2)).copy()


def make_loader(images, labels, batch_size, shuffle):
    x = torch.from_numpy(normalize_images(images))
    y = torch.as_tensor(labels, dtype=torch.long)
    dataset = TensorDataset(x, y)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


# ------------------------------------------------------------
# 4. Training and validation
# ------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


def train_model(model, train_loader, val_loader, epochs, learning_rate, device, run_name):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": []
    }

    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        start = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        elapsed = time.time() - start
        print(
            f"{run_name} | Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f}, train acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, val acc {val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

    # Select the checkpoint with the highest validation accuracy.
    model.load_state_dict(best_state)
    return model, history, best_val_acc


# ------------------------------------------------------------
# 5. Test metrics: errors and confidence
# ------------------------------------------------------------

@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()

    all_probs = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())

    probabilities = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels

    accuracy = float(correct.mean())
    error_rate = 1.0 - accuracy
    mean_confidence = float(confidence.mean())

    if correct.any():
        confidence_correct = float(confidence[correct].mean())
    else:
        confidence_correct = float("nan")

    if (~correct).any():
        confidence_wrong = float(confidence[~correct].mean())
    else:
        confidence_wrong = float("nan")

    # Expected calibration error with 15 equal-width confidence bins.
    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, 16)
    for i in range(15):
        if i == 14:
            in_bin = (confidence >= bin_edges[i]) & (confidence <= bin_edges[i + 1])
        else:
            in_bin = (confidence >= bin_edges[i]) & (confidence < bin_edges[i + 1])
        if in_bin.any():
            bin_accuracy = correct[in_bin].mean()
            bin_confidence = confidence[in_bin].mean()
            ece += in_bin.mean() * abs(bin_accuracy - bin_confidence)

    per_class_accuracy = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = labels == class_id
        per_class_accuracy[class_name] = (
            float((predictions[mask] == labels[mask]).mean()) if mask.any() else float("nan")
        )

    return {
        "accuracy": accuracy,
        "error_rate": error_rate,
        "mean_confidence": mean_confidence,
        "confidence_correct": confidence_correct,
        "confidence_wrong": confidence_wrong,
        "ece": float(ece),
        "per_class_accuracy": per_class_accuracy
    }


# ------------------------------------------------------------
# 6. Plots and report files
# ------------------------------------------------------------

def save_learning_curves(history, model_name, condition, output_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title(f"{model_name} - {condition}: Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Validation")
    axes[1].set_title(f"{model_name} - {condition}: Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    filename = f"{model_name.lower()}_{condition}_curves.png"
    fig.savefig(os.path.join(output_dir, filename), dpi=160)
    plt.close(fig)


def save_results_csv(results, output_dir):
    path = os.path.join(output_dir, "q2_test_results.csv")
    fields = [
        "condition", "model", "parameters", "validation_accuracy",
        "test_accuracy", "test_error_rate", "mean_confidence",
        "confidence_correct", "confidence_wrong", "ece"
    ]

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in fields})

    per_class_path = os.path.join(output_dir, "q2_per_class_accuracy.csv")
    with open(per_class_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "model"] + CLASS_NAMES)
        for row in results:
            values = [row["condition"], row["model"]]
            values += [row["per_class_accuracy"][name] for name in CLASS_NAMES]
            writer.writerow(values)


def print_results(results):
    print("\n" + "=" * 105)
    print("FINAL OFFICIAL CIFAR-10 TEST RESULTS")
    print("=" * 105)
    print(
        f"{'Condition':<15} {'Model':<8} {'Params':>12} "
        f"{'Val Acc':>9} {'Test Acc':>10} {'Error':>9} "
        f"{'Mean Conf.':>11} {'ECE':>8}"
    )
    for r in results:
        print(
            f"{r['condition']:<15} {r['model']:<8} "
            f"{r['parameters']:>12,} "
            f"{r['validation_accuracy']:>9.4f} "
            f"{r['test_accuracy']:>10.4f} "
            f"{r['test_error_rate']:>9.4f} "
            f"{r['mean_confidence']:>11.4f} "
            f"{r['ece']:>8.4f}"
        )

    print("\nConfidence on correctly classified examples:")
    for r in results:
        print(
            f"{r['condition']} / {r['model']}: "
            f"{r['confidence_correct']:.4f}"
        )

    print("\nConfidence on incorrectly classified examples:")
    for r in results:
        print(
            f"{r['condition']} / {r['model']}: "
            f"{r['confidence_wrong']:.4f}"
        )


# ------------------------------------------------------------
# 7. Main experiment
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./q2_results")
    args = parser.parse_args()

    set_seed(SEED)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Seed from roll number:", SEED)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)

    # Download/load CIFAR-10. The official test set is kept separate.
    train_dataset = CIFAR10(
        root=args.data_dir, train=True, download=True
    )
    test_dataset = CIFAR10(
        root=args.data_dir, train=False, download=True
    )

    x_all = train_dataset.data
    y_all = np.asarray(train_dataset.targets, dtype=np.int64)
    x_test_clean = test_dataset.data
    y_test = np.asarray(test_dataset.targets, dtype=np.int64)

    # Assignment-required 45,000 / 5,000 stratified split.
    indices = np.arange(len(y_all))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=5000,
        random_state=SEED,
        stratify=y_all
    )

    x_train_clean = x_all[train_indices]
    y_train = y_all[train_indices]
    x_val_clean = x_all[val_indices]
    y_val = y_all[val_indices]

    print(
        f"Train: {len(y_train)}, validation: {len(y_val)}, "
        f"official test: {len(y_test)}"
    )

    # Build all three experimental conditions.
    permutation = make_fixed_pixel_permutation(SEED)

    conditions = {
        "clean": (
            x_train_clean, x_val_clean, x_test_clean
        ),
        "permuted": (
            apply_spatial_permutation(x_train_clean, permutation),
            apply_spatial_permutation(x_val_clean, permutation),
            apply_spatial_permutation(x_test_clean, permutation)
        ),
        "occluded": (
            apply_central_occlusion(x_train_clean),
            apply_central_occlusion(x_val_clean),
            apply_central_occlusion(x_test_clean)
        )
    }

    results = []

    # Identical training protocol for CNN and MLP:
    # same split, examples, batch size, optimizer, learning rate, epoch budget,
    # validation checkpoint rule, and no data augmentation.
    # Architecture-specific inductive bias is the intended difference.
    for condition_name, (x_train, x_val, x_test) in conditions.items():
        print("\n" + "#" * 80)
        print("EXPERIMENT:", condition_name.upper())
        print("#" * 80)

        train_loader = make_loader(
            x_train, y_train, args.batch_size, shuffle=True
        )
        val_loader = make_loader(
            x_val, y_val, args.batch_size, shuffle=False
        )
        test_loader = make_loader(
            x_test, y_test, args.batch_size, shuffle=False
        )

        for model_name, model_class in [("MLP", MLP), ("CNN", CNN)]:
            # Reset initialization seed so runs are reproducible.
            set_seed(SEED + len(results) + 1)
            model = model_class()
            parameter_count = count_parameters(model)

            print(f"\nTraining {model_name}; parameters: {parameter_count:,}")

            trained_model, history, best_val_acc = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=args.epochs,
                learning_rate=1e-3,
                device=device,
                run_name=f"{condition_name}/{model_name}"
            )

            # Evaluate the official test set only after model selection.
            test_metrics = evaluate_model(trained_model, test_loader, device)

            row = {
                "condition": condition_name,
                "model": model_name,
                "parameters": parameter_count,
                "validation_accuracy": best_val_acc,
                **{
                    key: value for key, value in test_metrics.items()
                }
            }
            results.append(row)

            save_learning_curves(
                history, model_name, condition_name, args.output_dir
            )

            model_path = os.path.join(
                args.output_dir,
                f"{model_name.lower()}_{condition_name}.pt"
            )
            torch.save(
                {
                    "model_state_dict": trained_model.state_dict(),
                    "model_name": model_name,
                    "condition": condition_name,
                    "seed": SEED,
                    "validation_accuracy": best_val_acc,
                    "parameters": parameter_count
                },
                model_path
            )

            print(
                f"{model_name} {condition_name} test accuracy: "
                f"{test_metrics['accuracy']:.4f}; "
                f"error: {test_metrics['error_rate']:.4f}; "
                f"mean confidence: {test_metrics['mean_confidence']:.4f}; "
                f"ECE: {test_metrics['ece']:.4f}"
            )

        # Release data loaders before moving to the next condition.
        del train_loader, val_loader, test_loader

    save_results_csv(results, args.output_dir)
    print_results(results)

    print("\nPer-class test accuracy:")
    for row in results:
        print(f"\n{row['condition']} / {row['model']}")
        for class_name, accuracy in row["per_class_accuracy"].items():
            print(f"  {class_name:<12}: {accuracy:.4f}")

    print("\nFiles saved in:", os.path.abspath(args.output_dir))
    print("  q2_test_results.csv")
    print("  q2_per_class_accuracy.csv")
    print("  *_curves.png")
    print("  *.pt model checkpoints")


if __name__ == "__main__":
    main()
