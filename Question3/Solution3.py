"""
Question 3 - CIFAR-10 Convolutional Autoencoders
------------------------------------------------
Q3(a): Compare three convolutional autoencoders with bottlenecks 64, 256, 1024.
Q3(b): Train a Gaussian-noise denoising autoencoder and compare a fixed CNN
       classifier on noisy images and on reconstructions.
Q3(c): Evaluate class information in frozen encoder representations using
       linear probes (the encoders are never fine-tuned).

Requirements:
    pip install torch torchvision numpy scikit-learn matplotlib

Run:
    python q3_cifar10_autoencoders.py

The script downloads CIFAR-10 automatically. It uses the official 50,000-image
training set for a stratified 90/10 train/validation split and keeps the
official 10,000-image test set untouched until final evaluation.
"""

import os
import json
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score


# ----------------------------- Configuration -----------------------------

SEED = 26014
DATA_DIR = "./data"
OUTPUT_DIR = "./q3_results"

BATCH_SIZE = 128
NUM_WORKERS = 2

CLASSIFIER_EPOCHS = 15
AUTOENCODER_EPOCHS = 20
DENOISING_EPOCHS = 20

LEARNING_RATE = 1e-3
NOISE_STD = 0.25

BOTTLENECK_SIZES = [64, 256, 1024]

# Set to True only if you want to retrain everything from scratch.
RETRAIN = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------- Utilities --------------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_json(data, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def add_gaussian_noise(images, noise_std=NOISE_STD):
    noisy = images + noise_std * torch.randn_like(images)
    return torch.clamp(noisy, 0.0, 1.0)


def get_cifar10_loaders():
    transform = transforms.ToTensor()

    train_full = datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform
    )
    test_dataset = datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform
    )

    targets = np.array(train_full.targets)
    indices = np.arange(len(targets))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.10,
        random_state=SEED,
        stratify=targets
    )

    train_dataset = Subset(train_full, train_indices)
    val_dataset = Subset(train_full, val_indices)

    pin_memory = DEVICE.type == "cuda"

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=pin_memory
    )
    train_eval_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin_memory
    )

    return train_loader, train_eval_loader, val_loader, test_loader


# ---------------------------- CNN Classifier ------------------------------

class CIFAR10Classifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Linear(256, 10)

        self.register_buffer(
            "mean",
            torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def train_classifier(model, train_loader, val_loader):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_acc = 0.0

    for epoch in range(CLASSIFIER_EPOCHS):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        val_acc = evaluate_classifier(model, val_loader, mode="clean")
        avg_loss = running_loss / len(train_loader.dataset)

        print(
            f"Classifier Epoch [{epoch + 1}/{CLASSIFIER_EPOCHS}] "
            f"Loss: {avg_loss:.4f}  Validation accuracy: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                model.state_dict(),
                os.path.join(OUTPUT_DIR, "fixed_cnn_classifier.pth")
            )

    model.load_state_dict(
        torch.load(
            os.path.join(OUTPUT_DIR, "fixed_cnn_classifier.pth"),
            map_location=DEVICE
        )
    )
    return model


@torch.no_grad()
def evaluate_classifier(model, loader, mode="clean", autoencoder=None):
    model.eval()
    if autoencoder is not None:
        autoencoder.eval()

    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if mode == "noisy":
            inputs = add_gaussian_noise(images)
        elif mode == "clean_ae":
            inputs = add_gaussian_noise(images)
            inputs = autoencoder(inputs)
        elif mode == "denoising_ae":
            inputs = add_gaussian_noise(images)
            inputs = autoencoder(inputs)
        else:
            inputs = images

        outputs = model(inputs)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total


# -------------------------- Convolutional AE -------------------------------

class ConvAutoencoder(nn.Module):
    def __init__(self, bottleneck_size):
        super().__init__()

        # The convolutional encoder/decoder is identical for all models.
        # Only the dimension of the fully connected bottleneck changes.
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

        self.flatten_size = 128 * 4 * 4
        self.encoder_fc = nn.Linear(self.flatten_size, bottleneck_size)
        self.decoder_fc = nn.Linear(bottleneck_size, self.flatten_size)

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

        self.bottleneck_size = bottleneck_size

    def encode(self, x):
        x = self.encoder_conv(x)
        x = torch.flatten(x, 1)
        return self.encoder_fc(x)

    def decode(self, z):
        x = self.decoder_fc(z)
        x = x.view(-1, 128, 4, 4)
        return self.decoder_conv(x)

    def forward(self, x):
        return self.decode(self.encode(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_autoencoder(model, train_loader, val_loader, denoising=False,
                      epochs=AUTOENCODER_EPOCHS, model_name="autoencoder"):
    model = model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_path = os.path.join(OUTPUT_DIR, model_name + ".pth")

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for clean_images, _ in train_loader:
            clean_images = clean_images.to(DEVICE)

            if denoising:
                inputs = add_gaussian_noise(clean_images)
                targets = clean_images
            else:
                inputs = clean_images
                targets = clean_images

            optimizer.zero_grad()
            reconstructed = model(inputs)
            loss = criterion(reconstructed, targets)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * clean_images.size(0)
            train_count += clean_images.size(0)

        val_loss = reconstruction_mse(
            model, val_loader, denoising=denoising
        )
        train_loss = train_loss_sum / train_count

        print(
            f"{model_name} Epoch [{epoch + 1}/{epochs}] "
            f"Train MSE: {train_loss:.6f}  Val MSE: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    return model, best_val_loss


@torch.no_grad()
def reconstruction_mse(model, loader, denoising=False, noisy_input=False):
    model.eval()
    total_squared_error = 0.0
    total_pixels = 0

    for clean_images, _ in loader:
        clean_images = clean_images.to(DEVICE)

        if denoising or noisy_input:
            inputs = add_gaussian_noise(clean_images)
        else:
            inputs = clean_images

        reconstructed = model(inputs)
        total_squared_error += torch.sum(
            (reconstructed - clean_images) ** 2
        ).item()
        total_pixels += clean_images.numel()

    return total_squared_error / total_pixels


# ----------------------- Frozen Representation ----------------------------

@torch.no_grad()
def extract_representations(model, loader, noisy=True):
    model.eval()
    all_features = []
    all_labels = []

    for images, labels in loader:
        images = images.to(DEVICE)

        if noisy:
            images = add_gaussian_noise(images)

        features = model.encode(images)
        all_features.append(features.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_features), np.concatenate(all_labels)


def evaluate_linear_probe(train_features, train_labels,
                          test_features, test_labels, name):
    # Encoder weights are frozen. Only this separate linear classifier is fit.
    probe = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="log_loss",
            max_iter=40,
            tol=1e-3,
            random_state=SEED,
            class_weight=None
        )
    )

    probe.fit(train_features, train_labels)
    predictions = probe.predict(test_features)
    accuracy = accuracy_score(test_labels, predictions)

    print(f"{name} frozen-encoder linear-probe test accuracy: {accuracy:.4f}")
    return accuracy


# ----------------------------- Visualisation ------------------------------

@torch.no_grad()
def save_reconstruction_examples(clean_ae, denoising_ae, test_loader):
    clean_ae.eval()
    denoising_ae.eval()

    images, _ = next(iter(test_loader))
    images = images[:8].to(DEVICE)
    noisy = add_gaussian_noise(images)

    clean_recon = clean_ae(noisy)
    denoise_recon = denoising_ae(noisy)

    images = images.cpu()
    noisy = noisy.cpu()
    clean_recon = clean_recon.cpu()
    denoise_recon = denoise_recon.cpu()

    fig, axes = plt.subplots(4, 8, figsize=(16, 8))

    rows = [
        (images, "Original"),
        (noisy, "Gaussian noisy"),
        (clean_recon, "Clean AE output"),
        (denoise_recon, "Denoising AE output")
    ]

    for row_idx, (row_images, row_title) in enumerate(rows):
        for col_idx in range(8):
            image = row_images[col_idx].permute(1, 2, 0).numpy()
            axes[row_idx, col_idx].imshow(np.clip(image, 0, 1))
            axes[row_idx, col_idx].axis("off")
            if col_idx == 0:
                axes[row_idx, col_idx].set_ylabel(row_title)

    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "reconstruction_examples.png"),
        dpi=200
    )
    plt.close()


def save_bottleneck_plot(results):
    sizes = [r["bottleneck"] for r in results]
    val_errors = [r["validation_mse"] for r in results]

    plt.figure(figsize=(7, 5))
    plt.plot(sizes, val_errors, marker="o")
    plt.xlabel("Bottleneck size")
    plt.ylabel("Validation reconstruction MSE")
    plt.title("Bottleneck capacity vs reconstruction error")
    plt.grid(True)
    plt.savefig(
        os.path.join(OUTPUT_DIR, "bottleneck_validation_mse.png"),
        dpi=200
    )
    plt.close()


# -------------------------------- Main -------------------------------------

def main():
    set_seed()
    make_dirs()

    print("Device:", DEVICE)
    print("Loading CIFAR-10...")
    train_loader, train_eval_loader, val_loader, test_loader = (
        get_cifar10_loaders()
    )

    # Q3(b): Train one fixed CNN classifier on clean training images.
    print("\n" + "=" * 70)
    print("TRAINING THE FIXED CNN CLASSIFIER")
    print("=" * 70)

    classifier = CIFAR10Classifier().to(DEVICE)
    classifier_path = os.path.join(
        OUTPUT_DIR, "fixed_cnn_classifier.pth"
    )

    if os.path.exists(classifier_path) and not RETRAIN:
        classifier.load_state_dict(
            torch.load(classifier_path, map_location=DEVICE)
        )
    else:
        classifier = train_classifier(
            classifier, train_loader, val_loader
        )

    # Q3(a): Train three clean convolutional autoencoders.
    print("\n" + "=" * 70)
    print("Q3(a): CLEAN AUTOENCODERS WITH DIFFERENT BOTTLENECKS")
    print("=" * 70)

    autoencoders = {}
    bottleneck_results = []

    for bottleneck in BOTTLENECK_SIZES:
        model_name = f"clean_ae_bottleneck_{bottleneck}"
        model_path = os.path.join(OUTPUT_DIR, model_name + ".pth")

        model = ConvAutoencoder(bottleneck).to(DEVICE)

        if os.path.exists(model_path) and not RETRAIN:
            model.load_state_dict(
                torch.load(model_path, map_location=DEVICE)
            )
            val_mse = reconstruction_mse(
                model, val_loader, denoising=False
            )
        else:
            model, val_mse = train_autoencoder(
                model,
                train_loader,
                val_loader,
                denoising=False,
                epochs=AUTOENCODER_EPOCHS,
                model_name=model_name
            )

        autoencoders[bottleneck] = model

        result = {
            "bottleneck": bottleneck,
            "parameters": count_parameters(model),
            "validation_mse": val_mse
        }
        bottleneck_results.append(result)

        print(
            f"Bottleneck={bottleneck}, "
            f"Parameters={result['parameters']:,}, "
            f"Validation MSE={val_mse:.6f}"
        )

    save_json(bottleneck_results, "q3a_bottleneck_results.json")
    save_bottleneck_plot(bottleneck_results)

    selected_result = min(
        bottleneck_results, key=lambda item: item["validation_mse"]
    )
    selected_bottleneck = selected_result["bottleneck"]
    clean_ae = autoencoders[selected_bottleneck]

    print(
        f"\nSelected clean AE bottleneck: {selected_bottleneck}"
        f" (lowest validation MSE)"
    )

    clean_test_mse = reconstruction_mse(
        clean_ae, test_loader, denoising=False
    )
    print(f"Selected clean AE test reconstruction MSE: {clean_test_mse:.6f}")

    # Q3(b): Train a denoising AE with the selected bottleneck capacity.
    print("\n" + "=" * 70)
    print("Q3(b): DENOISING AUTOENCODER")
    print("=" * 70)

    denoising_ae = ConvAutoencoder(selected_bottleneck).to(DEVICE)
    denoising_ae, denoising_val_mse = train_autoencoder(
        denoising_ae,
        train_loader,
        val_loader,
        denoising=True,
        epochs=DENOISING_EPOCHS,
        model_name=f"denoising_ae_bottleneck_{selected_bottleneck}"
    )

    # Reconstruction quality on the official test set.
    # Reset the random seed before each pass so every method sees the
    # exact same Gaussian-noise realization for each test batch.
    set_seed(SEED + 100)
    noisy_test_mse = reconstruction_mse(
        clean_ae, test_loader, noisy_input=True
    )
    set_seed(SEED + 100)
    denoising_test_mse = reconstruction_mse(
        denoising_ae, test_loader, denoising=True
    )

    # The same fixed classifier is evaluated in all three conditions.
    set_seed(SEED + 200)
    clean_test_accuracy = evaluate_classifier(
        classifier, test_loader, mode="clean"
    )
    set_seed(SEED + 300)
    corrupted_test_accuracy = evaluate_classifier(
        classifier, test_loader, mode="noisy"
    )
    set_seed(SEED + 300)
    clean_ae_accuracy = evaluate_classifier(
        classifier, test_loader, mode="clean_ae",
        autoencoder=clean_ae
    )
    set_seed(SEED + 300)
    denoising_ae_accuracy = evaluate_classifier(
        classifier, test_loader, mode="denoising_ae",
        autoencoder=denoising_ae
    )

    classifier_results = {
        "clean_test_accuracy": clean_test_accuracy,
        "corrupted_test_accuracy": corrupted_test_accuracy,
        "clean_ae_reconstruction_accuracy": clean_ae_accuracy,
        "denoising_ae_reconstruction_accuracy": denoising_ae_accuracy
    }

    print("\nClassification results using the SAME fixed CNN:")
    for key, value in classifier_results.items():
        print(f"{key}: {value:.4f}")

    reconstruction_results = {
        "corrupted_input_test_mse": noisy_test_mse,
        "clean_autoencoder_on_corrupted_test_mse": noisy_test_mse,
        "denoising_autoencoder_test_mse": denoising_test_mse,
        "clean_autoencoder_clean_test_mse": clean_test_mse,
        "denoising_validation_mse": denoising_val_mse
    }

    print("\nReconstruction MSE results:")
    for key, value in reconstruction_results.items():
        print(f"{key}: {value:.6f}")

    save_json(classifier_results, "q3b_classifier_results.json")
    save_json(reconstruction_results, "q3b_reconstruction_results.json")

    save_reconstruction_examples(
        clean_ae, denoising_ae, test_loader
    )

    # Q3(c): Frozen encoders + linear probes.
    # Both encoders receive the same corrupted inputs for a fair comparison.
    print("\n" + "=" * 70)
    print("Q3(c): CLASS INFORMATION IN FROZEN REPRESENTATIONS")
    print("=" * 70)

    set_seed(SEED + 400)
    train_features_clean, train_labels = extract_representations(
        clean_ae, train_eval_loader, noisy=True
    )
    set_seed(SEED + 500)
    test_features_clean, test_labels = extract_representations(
        clean_ae, test_loader, noisy=True
    )

    set_seed(SEED + 400)
    train_features_denoise, _ = extract_representations(
        denoising_ae, train_eval_loader, noisy=True
    )
    set_seed(SEED + 500)
    test_features_denoise, _ = extract_representations(
        denoising_ae, test_loader, noisy=True
    )

    clean_probe_accuracy = evaluate_linear_probe(
        train_features_clean,
        train_labels,
        test_features_clean,
        test_labels,
        "Clean AE"
    )

    denoising_probe_accuracy = evaluate_linear_probe(
        train_features_denoise,
        train_labels,
        test_features_denoise,
        test_labels,
        "Denoising AE"
    )

    representation_results = {
        "clean_ae_frozen_encoder_linear_probe_test_accuracy":
            clean_probe_accuracy,
        "denoising_ae_frozen_encoder_linear_probe_test_accuracy":
            denoising_probe_accuracy,
        "clean_ae_reconstruction_test_mse": noisy_test_mse,
        "denoising_ae_reconstruction_test_mse": denoising_test_mse
    }

    save_json(representation_results, "q3c_representation_results.json")

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print("\nQ3(a) Bottleneck comparison:")
    for result in bottleneck_results:
        print(
            f"Latent={result['bottleneck']:4d} | "
            f"Parameters={result['parameters']:10,d} | "
            f"Val MSE={result['validation_mse']:.6f}"
        )

    print("\nQ3(b) Fixed CNN classification:")
    for key, value in classifier_results.items():
        print(f"{key}: {value:.4f}")

    print("\nQ3(c) Frozen representation linear probes:")
    print(f"Clean AE:      {clean_probe_accuracy:.4f}")
    print(f"Denoising AE:  {denoising_probe_accuracy:.4f}")

    print(f"\nAll outputs are saved in: {OUTPUT_DIR}")
    print("Important files:")
    print("  q3a_bottleneck_results.json")
    print("  q3b_classifier_results.json")
    print("  q3b_reconstruction_results.json")
    print("  q3c_representation_results.json")
    print("  bottleneck_validation_mse.png")
    print("  reconstruction_examples.png")
    print("  *.pth model checkpoints")


if __name__ == "__main__":
    main()
