import os
import copy
import time
import random
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# ============================================================
# 1. Reproducibility
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


# ============================================================
# 2. CNN Architecture - Faster Version
# Input: 100 x 100 x 3
# ============================================================

class RAFCNNFast(nn.Module):
    def __init__(self, num_classes=7, dropout_rate=0.5):
        super(RAFCNNFast, self).__init__()

        self.features = nn.Sequential(
            # ------------------------------------------------
            # Block 1
            # Input: 3 x 100 x 100
            # Output: 64 x 50 x 50
            # ------------------------------------------------
            nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ------------------------------------------------
            # Block 2
            # Output: 96 x 25 x 25
            # ------------------------------------------------
            nn.Conv2d(
                in_channels=64,
                out_channels=96,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ------------------------------------------------
            # Block 3
            # Output: 128 x 25 x 25
            # ------------------------------------------------
            nn.Conv2d(
                in_channels=96,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # ------------------------------------------------
            # Block 4
            # Output: 128 x 12 x 12
            # ------------------------------------------------
            nn.Conv2d(
                in_channels=128,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # ------------------------------------------------
            # Block 5
            # Output: 256 x 12 x 12
            # ------------------------------------------------
            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # ------------------------------------------------
            # Block 6
            # Output: 256 x 12 x 12
            # ------------------------------------------------
            nn.Conv2d(
                in_channels=256,
                out_channels=256,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # ------------------------------------------------
            # Important optimization:
            # Converts 256 x 12 x 12 into 256 x 1 x 1
            # This removes the huge fully connected layer.
            # ------------------------------------------------
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),

            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ============================================================
# 3. Mean and Standard Deviation Calculation
# ============================================================

def calculate_mean_std_exact(loader):
    channels_sum = torch.zeros(3)
    channels_squared_sum = torch.zeros(3)
    total_pixels = 0

    for images, _ in loader:
        batch_size, channels, height, width = images.shape

        channels_sum += images.sum(dim=[0, 2, 3])
        channels_squared_sum += (images ** 2).sum(dim=[0, 2, 3])

        total_pixels += batch_size * height * width

    mean = channels_sum / total_pixels
    std = torch.sqrt((channels_squared_sum / total_pixels) - mean ** 2)

    return mean, std


# ============================================================
# 4. Training Function with Mixed Precision
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)



        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, dim=1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# 5. Evaluation Function
# ============================================================

def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy, all_labels, all_predictions


# ============================================================
# 6. Early Stopping
# ============================================================

class EarlyStopping:
    def __init__(self, patience=20, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.should_stop = True


# ============================================================
# 7. Main Function
# ============================================================

def main():
    set_seed(42)

    # ========================================================
    # Configuration
    # ========================================================

    DATASET_DIR = os.getenv("RAF_DATASET_DIR", "raf_dataset")

    TRAIN_DIR = os.path.join(DATASET_DIR, "train")
    TEST_DIR = os.path.join(DATASET_DIR, "test")

    IMG_SIZE = 100
    BATCH_SIZE = int(os.getenv("RAF_BATCH_SIZE", "64"))
    NUM_CLASSES = 7

    EPOCHS = int(os.getenv("RAF_EPOCHS", "150"))
    LEARNING_RATE = float(os.getenv("RAF_LR", "0.001"))
    WEIGHT_DECAY = float(os.getenv("RAF_WEIGHT_DECAY", "0.0001"))
    DROPOUT_RATE = float(os.getenv("RAF_DROPOUT", "0.5"))

    VALIDATION_SPLIT = 0.15
    EARLY_STOPPING_PATIENCE = int(os.getenv("RAF_PATIENCE", "20"))

    OUTPUT_DIR = os.getenv("RAF_OUTPUT_DIR", "outputs_fast")

    # On Windows, if num_workers=4 causes issues, run:
    # set RAF_NUM_WORKERS=0
    # or change the default below to 0.
    NUM_WORKERS = int(os.getenv("RAF_NUM_WORKERS", "4"))

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PIN_MEMORY = DEVICE.type == "cuda"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_raf_cnn_100_fast.pth")

    print("=" * 60)
    print("Device Information")
    print("=" * 60)
    print(f"Using device: {DEVICE}")

    if DEVICE.type == "cuda":
        try:
            torch.zeros(1, device=DEVICE)
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        except RuntimeError as exc:
            raise RuntimeError(
                "CUDA is visible, but this PyTorch build cannot run on the detected GPU. "
                "Use a PyTorch build that supports your GPU compute capability, "
                "or run without CUDA to use CPU."
            ) from exc

    print("\n" + "=" * 60)
    print("Configuration")
    print("=" * 60)
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Image size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"Dropout rate: {DROPOUT_RATE}")
    print(f"Validation split: {VALIDATION_SPLIT}")
    print(f"Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    print(f"Num workers: {NUM_WORKERS}")
    print(f"Output directory: {OUTPUT_DIR}")

    for required_dir in (TRAIN_DIR, TEST_DIR):
        if not os.path.isdir(required_dir):
            raise FileNotFoundError(
                f"Required dataset directory not found: {required_dir}. "
                "Set RAF_DATASET_DIR to a folder containing train/ and test/."
            )

    # ========================================================
    # Calculate Mean and Std from Training Data
    # ========================================================

    basic_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])

    train_dataset_for_stats = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=basic_transform
    )

    train_loader_for_stats = DataLoader(
        train_dataset_for_stats,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    print("\nCalculating training dataset mean and standard deviation...")

    mean, std = calculate_mean_std_exact(train_loader_for_stats)

    mean = mean.tolist()
    std = std.tolist()

    print(f"Training Dataset Mean: {mean}")
    print(f"Training Dataset Std:  {std}")

    # ========================================================
    # Data Transformations
    # ========================================================

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),

        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),

        transforms.RandomResizedCrop(
            size=(IMG_SIZE, IMG_SIZE),
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1)
        ),

        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.15
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    # ========================================================
    # Load Dataset
    # ========================================================

    full_train_dataset = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=TEST_DIR,
        transform=test_transform
    )

    print("\n" + "=" * 60)
    print("Dataset Information")
    print("=" * 60)

    print("Class mapping:")
    print(full_train_dataset.class_to_idx)

    print(f"Total training images before validation split: {len(full_train_dataset)}")
    print(f"Total test images: {len(test_dataset)}")

    # ========================================================
    # Train / Validation Split
    # ========================================================

    total_train_size = len(full_train_dataset)
    val_size = int(total_train_size * VALIDATION_SPLIT)
    train_size = total_train_size - val_size

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Important:
    # Validation should not use augmentation.
    # random_split creates Subset objects, both referencing the same base dataset.
    # To give validation its own transform safely, create a separate dataset object
    # and reuse only the validation indices.
    val_indices = val_dataset.indices

    val_base_dataset = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=test_transform
    )

    val_dataset = torch.utils.data.Subset(
        val_base_dataset,
        val_indices
    )

    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")
    print(f"Testing samples: {len(test_dataset)}")

    # ========================================================
    # DataLoaders
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(NUM_WORKERS > 0)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(NUM_WORKERS > 0)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(NUM_WORKERS > 0)
    )

    # ========================================================
    # Model
    # ========================================================

    model = RAFCNNFast(
        num_classes=NUM_CLASSES,
        dropout_rate=DROPOUT_RATE
    ).to(DEVICE)

    print("\n" + "=" * 60)
    print("Model Architecture")
    print("=" * 60)
    print(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 60)
    print("Model Parameters")
    print("=" * 60)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # ========================================================
    # Loss Function, Optimizer, Scheduler, AMP
    # ========================================================

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
        weight_decay=WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    early_stopping = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=0.0001
    )

    # ========================================================
    # Training Loop
    # ========================================================

    best_val_loss = float("inf")
    best_model_weights = copy.deepcopy(model.state_dict())

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    print("\n" + "=" * 60)
    print("Training Started")
    print("=" * 60)

    start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=DEVICE,
            scaler=scaler
        )

        val_loss, val_acc, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=DEVICE
        )

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start_time

        print(
            f"Epoch [{epoch + 1:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"LR: {current_lr:.6f} | "
            f"Epoch Time: {epoch_time:.2f}s"
        )

        # Save the best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_weights = copy.deepcopy(model.state_dict())

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "class_to_idx": full_train_dataset.class_to_idx,
                "mean": mean,
                "std": std,
                "img_size": IMG_SIZE,
                "batch_size": BATCH_SIZE,
                "dropout_rate": DROPOUT_RATE,
                "model_name": "RAFCNNFast"
            }, MODEL_SAVE_PATH)

            print(f"Best model saved at epoch {epoch + 1}")

        early_stopping(val_loss)

        if early_stopping.should_stop:
            print(f"\nEarly stopping triggered at epoch {epoch + 1}")
            break

    end_time = time.time()
    training_time = end_time - start_time

    print("\n" + "=" * 60)
    print("Training Completed")
    print("=" * 60)
    print(f"Training time: {training_time / 60:.2f} minutes")

    # Load best model weights
    model.load_state_dict(best_model_weights)

    # ========================================================
    # Test Evaluation
    # ========================================================

    print("\n" + "=" * 60)
    print("Testing Started")
    print("=" * 60)

    test_loss, test_acc, y_true, y_pred = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=DEVICE
    )

    print("\n" + "=" * 60)
    print("Final Test Results")
    print("=" * 60)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc * 100:.2f}%")

    # ========================================================
    # Classification Report
    # ========================================================

    class_names = test_dataset.classes

    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )

    print(report)

    report_path = os.path.join(OUTPUT_DIR, "classification_report_raf_cnn_100_fast.txt")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    # ========================================================
    # Confusion Matrix
    # ========================================================

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title("Confusion Matrix - RAF CNN 100x100 Fast")

    confusion_matrix_path = os.path.join(
        OUTPUT_DIR,
        "confusion_matrix_raf_cnn_100_fast.png"
    )

    plt.savefig(
        confusion_matrix_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ========================================================
    # Plot Training and Validation Loss
    # ========================================================

    epochs_range = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs_range,
        history["train_loss"],
        label="Train Loss"
    )

    plt.plot(
        epochs_range,
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    loss_curve_path = os.path.join(
        OUTPUT_DIR,
        "loss_curve_raf_cnn_100_fast.png"
    )

    plt.savefig(
        loss_curve_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # Plot Training and Validation Accuracy
    # ========================================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs_range,
        np.array(history["train_acc"]) * 100,
        label="Train Accuracy"
    )

    plt.plot(
        epochs_range,
        np.array(history["val_acc"]) * 100,
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)

    accuracy_curve_path = os.path.join(
        OUTPUT_DIR,
        "accuracy_curve_raf_cnn_100_fast.png"
    )

    plt.savefig(
        accuracy_curve_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # Save Final Model
    # ========================================================

    final_model_path = os.path.join(
        OUTPUT_DIR,
        "final_raf_cnn_100_fast.pth"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_idx": full_train_dataset.class_to_idx,
            "mean": mean,
            "std": std,
            "img_size": IMG_SIZE,
            "dropout_rate": DROPOUT_RATE,
            "model_name": "RAFCNNFast"
        },
        final_model_path
    )

    print("\n" + "=" * 60)
    print("Saved Files")
    print("=" * 60)
    print(f"1. Best checkpoint: {MODEL_SAVE_PATH}")
    print(f"2. Final model: {final_model_path}")
    print(f"3. Classification report: {report_path}")
    print(f"4. Confusion matrix: {confusion_matrix_path}")
    print(f"5. Loss curve: {loss_curve_path}")
    print(f"6. Accuracy curve: {accuracy_curve_path}")


# ============================================================
# 8. Required for Windows multiprocessing
# ============================================================

if __name__ == "__main__":
    main()
