"""
train/train.py
--------------
Trains MobileNetWithExit on TinyImageNet.

Joint loss:
    total_loss = 0.3 * exit_loss + 1.0 * final_loss

Run from the project root:
    python train/train.py
"""

import sys
import os

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn

from data.tinyimagenet import get_loaders
from backbone.mobilenet_with_exit import MobileNetWithExit


# ── Config ─────────────────────────────────────────────────────────────────
DATA_ROOT  = "dataset"   # path to your dataset folder
EPOCHS     = 75
BATCH_SIZE = 64
LR         = 3e-4
EXIT_WEIGHT  = 0.5       # weight for early exit loss
FINAL_WEIGHT = 1.0       # weight for final classifier loss
SAVE_PATH  = "models/model_path2/model.pth"

# ── Device ─────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] Using: {device}")


def evaluate(model, val_loader, criterion):
    """Compute validation loss and accuracy."""
    model.eval()
    correct = 0
    total   = 0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            _, final_logits = model(images)           # only care about final head for val
            loss = criterion(final_logits, labels)
            val_loss += loss.item()

            preds = final_logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    accuracy = 100.0 * correct / total
    avg_loss = val_loss / len(val_loader)
    return avg_loss, accuracy


def train():
    # ── Data ───────────────────────────────────────────────────────────────
    train_loader, val_loader = get_loaders(
        data_root=DATA_ROOT,
        batch_size=BATCH_SIZE
    )

    # ── Model ──────────────────────────────────────────────────────────────
    model = MobileNetWithExit(num_classes=200).to(device)
    print("[Model] MobileNetWithExit initialized")

    # ── Loss & Optimizer ───────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # ── Training loop ──────────────────────────────────────────────────────
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # Forward pass: get both exit and final logits
            early_logits, final_logits = model(images)

            # Compute individual losses
            exit_loss  = criterion(early_logits, labels)
            final_loss = criterion(final_logits, labels)

            # Weighted joint loss
            total_loss = EXIT_WEIGHT * exit_loss + FINAL_WEIGHT * final_loss

            # Backpropagation
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()

            # Print progress every 50 batches
            if (batch_idx + 1) % 50 == 0:
                avg = running_loss / (batch_idx + 1)
                print(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(train_loader)} "
                      f"| Avg Loss: {avg:.4f}")

        # ── End-of-epoch validation ────────────────────────────────────────
        avg_train_loss = running_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        print(f"\nEpoch [{epoch}/{EPOCHS}] "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.2f}%\n")

    # ── Save model ─────────────────────────────────────────────────────────
    os.makedirs("models/model_path2", exist_ok=True)
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"[Saved] Model weights saved to '{SAVE_PATH}'")


if __name__ == "__main__":
    train()
