import argparse
import copy
import csv
import os
import random
import time
import gc

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR10
from sklearn.model_selection import train_test_split


ROLL_NUMBER = "M26CSE014"
SEED = int("".join(ch for ch in ROLL_NUMBER if ch.isdigit()))

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

CIFAR_MEAN = torch.tensor(
    [0.4914, 0.4822, 0.4465], dtype=torch.float32
).view(3, 1, 1)

CIFAR_STD = torch.tensor(
    [0.2470, 0.2435, 0.2616], dtype=torch.float32
).view(3, 1, 1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CIFARConditionDataset(Dataset):
    """
    Memory-efficient CIFAR-10 dataset.

    Images stay as uint8 arrays in memory. Normalization and the requested
    spatial transformation are performed one image at a time, avoiding
    several enormous float32 copies of the complete CIFAR-10 dataset.
    """

    def __init__(self, images, labels, indices, condition, permutation=None):
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.condition = condition
        self.permutation = permutation

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        image_index = int(self.indices[item])

        # Copy only this image (32 x 32 x 3), not the whole dataset.
        image = self.images[image_index].copy()

        if self.condition == "permuted":
            flat = image.reshape(32 * 32, 3)
            image = flat[self.permutation].reshape(32, 32, 3)

        elif self.condition == "occluded":
            # Central 8x8 patch, same operation for train/validation/test.
            image[12:20, 12:20, :] = 0

        # Convert HWC uint8 to CHW float32 and normalize.
        image = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
        image = (image - CIFAR_MEAN) / CIFAR_STD

        label = int(self.labels[image_index])
        return image, label


class MLP(nn.Module):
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


def make_loader(images, labels, indices, condition, permutation,
                batch_size, shuffle, device):
    dataset = CIFARConditionDataset(
        images=images,
        labels=labels,
        indices=indices,
        condition=condition,
        permutation=permutation
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False
    )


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

            n = labels.size(0)
            total_loss += loss.item() * n
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += n

    return total_loss / total_examples, total_correct / total_examples


def train_model(model, train_loader, val_loader, epochs, learning_rate,
                device, run_name):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_val_acc = -1.0
    best_state = None
    best_epoch = 0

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
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"{run_name} | Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f}, train acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, val acc {val_acc:.4f} | "
            f"{time.time() - start:.1f}s",
            flush=True
        )

    model.load_state_dict(best_state)
    return model, history, best_val_acc, best_epoch


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()

    all_probabilities = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

        all_probabilities.append(probabilities)
        all_labels.append(labels.numpy())

    probabilities = np.concatenate(all_probabilities, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels

    accuracy = float(correct.mean())
    error_rate = 1.0 - accuracy
    mean_confidence = float(confidence.mean())

    confidence_correct = (
        float(confidence[correct].mean()) if correct.any() else float("nan")
    )
    confidence_wrong = (
        float(confidence[~correct].mean()) if (~correct).any() else float("nan")
    )

    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, 16)

    for i in range(15):
        if i == 14:
            in_bin = (
                (confidence >= bin_edges[i]) &
                (confidence <= bin_edges[i + 1])
            )
        else:
            in_bin = (
                (confidence >= bin_edges[i]) &
                (confidence < bin_edges[i + 1])
            )

        if in_bin.any():
            bin_accuracy = correct[in_bin].mean()
            bin_confidence = confidence[in_bin].mean()
            ece += in_bin.mean() * abs(bin_accuracy - bin_confidence)

    per_class_accuracy = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = labels == class_id
        per_class_accuracy[class_name] = (
            float((predictions[mask] == labels[mask]).mean())
            if mask.any() else float("nan")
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
            # The metric dictionary calls this "accuracy"; export it as
            # "test_accuracy" to match the report table's column name.
            output_row = {
                "condition": row["condition"],
                "model": row["model"],
                "parameters": row["parameters"],
                "validation_accuracy": row["validation_accuracy"],
                "test_accuracy": row["accuracy"],
                "test_error_rate": row["error_rate"],
                "mean_confidence": row["mean_confidence"],
                "confidence_correct": row["confidence_correct"],
                "confidence_wrong": row["confidence_wrong"],
                "ece": row["ece"]
            }
            writer.writerow(output_row)

    per_class_path = os.path.join(output_dir, "q2_per_class_accuracy.csv")
    with open(per_class_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "model"] + CLASS_NAMES)

        for row in results:
            values = [row["condition"], row["model"]]
            values += [
                row["per_class_accuracy"][name] for name in CLASS_NAMES
            ]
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

    for row in results:
        print(
            f"{row['condition']:<15} {row['model']:<8} "
            f"{row['parameters']:>12,} "
            f"{row['validation_accuracy']:>9.4f} "
            f"{row['accuracy']:>10.4f} "
            f"{row['error_rate']:>9.4f} "
            f"{row['mean_confidence']:>11.4f} "
            f"{row['ece']:>8.4f}"
        )

    print("\nConfidence on correctly classified examples:")
    for row in results:
        print(
            f"{row['condition']} / {row['model']}: "
            f"{row['confidence_correct']:.4f}"
        )

    print("\nConfidence on incorrectly classified examples:")
    for row in results:
        print(
            f"{row['condition']} / {row['model']}: "
            f"{row['confidence_wrong']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 Assignment 3 - Question 2"
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./q2_results")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")

    set_seed(SEED)
    torch.set_num_threads(args.threads)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Seed from roll number:", SEED)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("CPU threads:", args.threads)

    print("\nLoading CIFAR-10...")
    train_dataset = CIFAR10(
        root=args.data_dir, train=True, download=True
    )
    test_dataset = CIFAR10(
        root=args.data_dir, train=False, download=True
    )

    # Keep original uint8 arrays; do not normalize/copy all images at once.
    x_train_all = train_dataset.data
    y_train_all = np.asarray(train_dataset.targets, dtype=np.int64)
    x_test = test_dataset.data
    y_test = np.asarray(test_dataset.targets, dtype=np.int64)

    indices = np.arange(len(y_train_all))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=5000,
        random_state=SEED,
        stratify=y_train_all
    )

    print(
        f"Train: {len(train_indices)}, validation: {len(val_indices)}, "
        f"official test: {len(y_test)}"
    )

    # A single fixed permutation is shared by every image and RGB channel.
    permutation = np.random.default_rng(SEED + 200).permutation(32 * 32)

    conditions = ["clean", "permuted", "occluded"]
    results = []

    for condition_index, condition in enumerate(conditions):
        print("\n" + "#" * 80)
        print("EXPERIMENT:", condition.upper())
        print("#" * 80, flush=True)

        train_loader = make_loader(
            x_train_all, y_train_all, train_indices,
            condition, permutation, args.batch_size, True, device
        )
        val_loader = make_loader(
            x_train_all, y_train_all, val_indices,
            condition, permutation, args.batch_size, False, device
        )
        test_indices = np.arange(len(y_test))
        test_loader = make_loader(
            x_test, y_test, test_indices,
            condition, permutation, args.batch_size, False, device
        )

        for model_index, (model_name, model_class) in enumerate(
            [("MLP", MLP), ("CNN", CNN)]
        ):
            run_seed = SEED + condition_index * 10 + model_index + 1
            set_seed(run_seed)

            model = model_class()
            parameter_count = count_parameters(model)

            print(
                f"\nTraining {model_name}; parameters: {parameter_count:,}",
                flush=True
            )

            trained_model, history, best_val_acc, best_epoch = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=args.epochs,
                learning_rate=1e-3,
                device=device,
                run_name=f"{condition}/{model_name}"
            )

            # Evaluate official test set only after validation-based selection.
            test_metrics = evaluate_model(
                trained_model, test_loader, device
            )

            row = {
                "condition": condition,
                "model": model_name,
                "parameters": parameter_count,
                "validation_accuracy": best_val_acc,
                "best_epoch": best_epoch,
                **test_metrics
            }
            results.append(row)

            save_learning_curves(
                history, model_name, condition, args.output_dir
            )

            model_path = os.path.join(
                args.output_dir,
                f"{model_name.lower()}_{condition}.pt"
            )
            torch.save(
                {
                    "model_state_dict": trained_model.state_dict(),
                    "model_name": model_name,
                    "condition": condition,
                    "seed": run_seed,
                    "validation_accuracy": best_val_acc,
                    "best_epoch": best_epoch,
                    "parameters": parameter_count
                },
                model_path
            )

            print(
                f"{model_name} {condition} test accuracy: "
                f"{test_metrics['accuracy']:.4f}; "
                f"error: {test_metrics['error_rate']:.4f}; "
                f"mean confidence: {test_metrics['mean_confidence']:.4f}; "
                f"ECE: {test_metrics['ece']:.4f}",
                flush=True
            )

            # Release model and its optimizer/activation memory before next run.
            del trained_model, model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Save partial results after each condition, so completed experiments
        # remain available if a later experiment is interrupted.
        save_results_csv(results, args.output_dir)
        print_results(results)

        del train_loader, val_loader, test_loader
        gc.collect()

    save_results_csv(results, args.output_dir)
    print_results(results)

    print("\nPer-class test accuracy:")
    for row in results:
        print(f"\n{row['condition']} / {row['model']}")
        for class_name, class_accuracy in row["per_class_accuracy"].items():
            print(f"  {class_name:<12}: {class_accuracy:.4f}")

    print("\nFiles saved in:", os.path.abspath(args.output_dir))
    print("  q2_test_results.csv")
    print("  q2_per_class_accuracy.csv")
    print("  *_curves.png")
    print("  *.pt model checkpoints")


if __name__ == "__main__":
    main()
