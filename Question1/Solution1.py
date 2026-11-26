
import os
import random
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROLL_NUMBER = "M26CSE014"
SEED = int("".join(filter(str.isdigit, ROLL_NUMBER)))

BATCH_SIZE = 128
Q1A_EPOCHS = 30
Q1B_EPOCHS = 100
LEARNING_RATE = 0.001

DATA_DIR = "./data"
OUTPUT_DIR = "./q1_results"

NUM_WORKERS = 2

os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Seed:", SEED)


# ============================================================
# DATASET AND TRANSFORMS
# ============================================================

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

normal_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

augmented_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


class CIFAR10Subset(Dataset):

    def __init__(self, dataset, indices, transform):

        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        image, label = self.dataset[self.indices[index]]

        image = self.transform(image)

        return image, label


print("\nDownloading / loading CIFAR-10...")

raw_train = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True
)

labels = np.array(raw_train.targets)
indices = np.arange(len(raw_train))


# Stratified 45000 / 5000 split

train_indices, val_indices = train_test_split(
    indices,
    test_size=5000,
    random_state=SEED,
    stratify=labels
)

print("Training samples:", len(train_indices))
print("Validation samples:", len(val_indices))


# ============================================================
# DATALOADERS
# ============================================================

def make_loaders(augmentation=False, selected_indices=None):

    if selected_indices is None:
        selected_indices = train_indices

    if augmentation:
        train_transform = augmented_transform
    else:
        train_transform = normal_transform

    train_dataset = CIFAR10Subset(
        raw_train,
        selected_indices,
        train_transform
    )

    train_eval_dataset = CIFAR10Subset(
        raw_train,
        selected_indices,
        normal_transform
    )

    val_dataset = CIFAR10Subset(
        raw_train,
        val_indices,
        normal_transform
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        generator=generator
    )

    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    return train_loader, train_eval_loader, val_loader


# ============================================================
# MLP MODEL
# ============================================================

class MLP(nn.Module):

    def __init__(self, hidden_layers):

        super().__init__()

        layers = []

        input_size = 3 * 32 * 32

        for hidden_size in hidden_layers:

            layers.append(
                nn.Linear(input_size, hidden_size)
            )

            layers.append(nn.ReLU())

            input_size = hidden_size

        layers.append(
            nn.Linear(input_size, 10)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        x = x.view(x.size(0), -1)

        return self.network(x)


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    accuracy = 100 * correct / total
    average_loss = total_loss / total

    return average_loss, accuracy


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_model(
    model,
    train_loader,
    train_eval_loader,
    val_loader,
    epochs,
    name
):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "generalization_gap": []
    }

    best_val_accuracy = -1
    best_state = None
    best_epoch = 0

    for epoch in range(epochs):

        model.train()

        progress = tqdm(
            train_loader,
            desc=f"{name}: Epoch {epoch + 1}/{epochs}"
        )

        for images, labels in progress:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

        # Measure training performance on clean images

        train_loss, train_accuracy = evaluate(
            model,
            train_eval_loader,
            criterion
        )

        # Measure validation performance

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion
        )

        gap = train_accuracy - val_accuracy

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        history["generalization_gap"].append(gap)

        print(
            f"\nEpoch {epoch + 1}/{epochs}"
            f"\nTrain Accuracy: {train_accuracy:.2f}%"
            f"\nValidation Accuracy: {val_accuracy:.2f}%"
            f"\nTrain Loss: {train_loss:.4f}"
            f"\nValidation Loss: {val_loss:.4f}"
            f"\nGeneralization Gap: {gap:.2f}%"
        )

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch + 1

    model.load_state_dict(best_state)

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        f"{OUTPUT_DIR}/{name}_history.csv",
        index=False
    )

    torch.save(
        model.state_dict(),
        f"{OUTPUT_DIR}/{name}_best.pth"
    )

    print("\nBest validation accuracy:", best_val_accuracy)
    print("Best epoch:", best_epoch)

    return model, history_df, best_epoch


# ============================================================
# PLOTTING FUNCTION
# ============================================================

def plot_curves(histories, title, filename):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    for name, history in histories.items():

        axes[0].plot(
            history["epoch"],
            history["train_accuracy"],
            label=name + " Train"
        )

        axes[0].plot(
            history["epoch"],
            history["val_accuracy"],
            linestyle="--",
            label=name + " Validation"
        )

        axes[1].plot(
            history["epoch"],
            history["train_loss"],
            label=name + " Train"
        )

        axes[1].plot(
            history["epoch"],
            history["val_loss"],
            linestyle="--",
            label=name + " Validation"
        )

    axes[0].set_title("Accuracy vs Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid()

    axes[1].set_title("Loss vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid()

    plt.suptitle(title)
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/{filename}",
        dpi=300
    )

    plt.show()
    plt.close()


# ============================================================
# QUESTION 1(a)
# STANDARD MLP VS AUGMENTED MLP
# ============================================================

print("\n================================")
print("QUESTION 1(a)")
print("================================")


# Standard MLP

train_loader, train_eval_loader, val_loader = make_loaders(
    augmentation=False
)

standard_mlp = MLP([1024, 512])

# Save initial weights for a controlled comparison

initial_state = copy.deepcopy(
    standard_mlp.state_dict()
)

print(
    "\nStandard MLP parameters:",
    count_parameters(standard_mlp)
)

standard_model, standard_history, standard_epoch = train_model(
    standard_mlp,
    train_loader,
    train_eval_loader,
    val_loader,
    Q1A_EPOCHS,
    "Q1a_Standard_MLP"
)


# Augmented MLP with identical initial weights

train_loader_aug, train_eval_loader_aug, val_loader_aug = make_loaders(
    augmentation=True
)

augmented_mlp = MLP([1024, 512])

augmented_mlp.load_state_dict(initial_state)

print(
    "\nAugmented MLP parameters:",
    count_parameters(augmented_mlp)
)

augmented_model, augmented_history, augmented_epoch = train_model(
    augmented_mlp,
    train_loader_aug,
    train_eval_loader_aug,
    val_loader_aug,
    Q1A_EPOCHS,
    "Q1a_Augmented_MLP"
)


# Q1(a) comparison table

q1a_results = pd.DataFrame({

    "Model": [
        "Standard MLP",
        "Augmented MLP"
    ],

    "Parameters": [
        count_parameters(standard_model),
        count_parameters(augmented_model)
    ],

    "Best Epoch": [
        standard_epoch,
        augmented_epoch
    ],

    "Best Validation Accuracy": [
        standard_history["val_accuracy"].max(),
        augmented_history["val_accuracy"].max()
    ],

    "Final Training Accuracy": [
        standard_history["train_accuracy"].iloc[-1],
        augmented_history["train_accuracy"].iloc[-1]
    ]
})

print("\nQ1(a) RESULTS")

print(q1a_results.to_string(index=False))

q1a_results.to_csv(
    f"{OUTPUT_DIR}/Q1a_comparison.csv",
    index=False
)


plot_curves(
    {
        "Standard MLP": standard_history,
        "Augmented MLP": augmented_history
    },
    "Q1(a): Standard MLP vs Augmented MLP",
    "Q1a_comparison.png"
)


# ============================================================
# QUESTION 1(b)
# MEMORISATION EXPERIMENT
# ============================================================

print("\n================================")
print("QUESTION 1(b)")
print("================================")


# Select only 5000 training examples

memorisation_indices, _ = train_test_split(
    train_indices,
    train_size=5000,
    random_state=SEED + 1,
    stratify=labels[train_indices]
)


print(
    "Memorisation training samples:",
    len(memorisation_indices)
)


mem_train_loader, mem_train_eval_loader, mem_val_loader = make_loaders(
    augmentation=False,
    selected_indices=memorisation_indices
)


# Large-capacity MLP

large_mlp = MLP([2048, 1024, 512])

print(
    "Memorisation MLP parameters:",
    count_parameters(large_mlp)
)


memorisation_model, memorisation_history, memorisation_epoch = train_model(
    large_mlp,
    mem_train_loader,
    mem_train_eval_loader,
    mem_val_loader,
    Q1B_EPOCHS,
    "Q1b_Memorisation_MLP"
)


# Plot memorisation curves

plot_curves(
    {
        "Large MLP": memorisation_history
    },
    "Q1(b): Memorisation Experiment",
    "Q1b_memorisation.png"
)


# ============================================================
# MEMORISATION TABLE
# ============================================================

memorisation_table = memorisation_history.copy()

memorisation_table.to_csv(
    f"{OUTPUT_DIR}/Q1b_memorisation_table.csv",
    index=False
)


print("\nMEMORISATION TABLE")

print(
    memorisation_table[
        [
            "epoch",
            "train_accuracy",
            "val_accuracy",
            "train_loss",
            "val_loss",
            "generalization_gap"
        ]
    ].to_string(index=False)
)


# ============================================================
# OFFICIAL CIFAR-10 TEST SET
# Used only after model selection is completed
# ============================================================

print("\n================================")
print("FINAL TEST EVALUATION")
print("================================")


test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=normal_transform
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)


criterion = nn.CrossEntropyLoss()


selected_models = {

    "Standard MLP": standard_model,

    "Augmented MLP": augmented_model,

    "Memorisation MLP": memorisation_model

}


test_results = []


for name, model in selected_models.items():

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion
    )

    test_results.append({

        "Model": name,

        "Parameters": count_parameters(model),

        "Test Loss": test_loss,

        "Test Accuracy (%)": test_accuracy

    })

    print(
        f"\n{name}"
        f"\nTest Loss: {test_loss:.4f}"
        f"\nTest Accuracy: {test_accuracy:.2f}%"
    )


test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    f"{OUTPUT_DIR}/Q1_final_test_results.csv",
    index=False
)


print("\nFINAL TEST RESULTS")

print(test_results_df.to_string(index=False))


# ============================================================
# EXPERIMENT SUMMARY
# ============================================================

summary = {

    "Roll Number": ROLL_NUMBER,

    "Seed": SEED,

    "Device": str(device),

    "Q1a Epochs": Q1A_EPOCHS,

    "Q1b Epochs": Q1B_EPOCHS,

    "Q1a Standard Parameters": count_parameters(standard_model),

    "Q1a Augmented Parameters": count_parameters(augmented_model),

    "Q1b Parameters": count_parameters(memorisation_model),

    "Q1a Standard Best Epoch": standard_epoch,

    "Q1a Augmented Best Epoch": augmented_epoch,

    "Q1b Best Validation Epoch": memorisation_epoch

}


pd.DataFrame([summary]).to_csv(
    f"{OUTPUT_DIR}/Q1_experiment_summary.csv",
    index=False
)


print("\n================================")
print("ALL EXPERIMENTS COMPLETED")
print("================================")

print("Results saved in:", OUTPUT_DIR)
