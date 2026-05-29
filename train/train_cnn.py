"""
Fine-tune MobileNetV3-Small for camera occlusion detection (single-frame).

This is the recommended approach for production:
- Pretrained on ImageNet → fine-tune on your occlusion data
- Lightweight: ~2.5M params, <5ms inference on Orin with TensorRT
- Export to ONNX → TensorRT for deployment

Usage:
    # Train
    python train_cnn.py --data_dir ../data --epochs 30 --batch_size 32

    # The best checkpoint is saved to ../models/cnn_best.pth
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from sklearn.metrics import classification_report, roc_auc_score
from tqdm import tqdm

# Make sure we can import dataset.py from the same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import OcclusionDataset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build_model(num_classes: int = 2, dropout: float = 0.3) -> nn.Module:
    """Build MobileNetV3-Small with custom classification head."""
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)

    # Replace classifier
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 1024),
        nn.Hardswish(inplace=True),
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(1024, 512),
        nn.Hardswish(inplace=True),
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(512, num_classes),
    )
    return model


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------


class EarlyStopping:
    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_labels, all_probs = [], []
    for images, labels in tqdm(loader, desc="Validating", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

        probs = torch.softmax(outputs, dim=1)[:, 1]
        all_labels.extend(labels.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    acc = correct / total
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
    return total_loss / total, acc, auc, all_labels, all_probs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Train CNN occlusion detector")
    parser.add_argument("--data_dir", default="../data", help="Path to dataset")
    parser.add_argument("--epochs", type=int, default=40, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output", default="../models/cnn_best.pth")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # 1. Datasets
    train_ds = OcclusionDataset(args.data_dir, split="train", img_size=args.img_size)
    val_ds = OcclusionDataset(args.data_dir, split="val", img_size=args.img_size)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # 2. Model
    model = build_model(num_classes=2)
    model = model.to(device)

    # 3. Loss & optimizer
    # Class weight helps when normal/occluded samples are imbalanced
    labels = [train_ds[i][1].item() for i in range(len(train_ds))]
    n_normal = labels.count(0)
    n_occluded = labels.count(1)
    class_weights = torch.tensor(
        [1.0, n_normal / max(n_occluded, 1)], dtype=torch.float32
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    early_stop = EarlyStopping(patience=10)

    # 4. Training loop
    best_auc = 0.0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, val_auc, y_true, y_prob = validate(
            model, val_loader, criterion, device
        )

        scheduler.step()

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train loss: {train_loss:.4f} acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f} acc: {val_acc:.4f} auc: {val_auc:.4f}"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auc": val_auc,
                    "val_acc": val_acc,
                    "args": vars(args),
                },
                output_path,
            )
            print(f"  → Saved best model (auc={val_auc:.4f})")

        if early_stop(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break

    # 5. Final evaluation
    print("\n" + "=" * 60)
    print("Loading best checkpoint for final evaluation...")
    ckpt = torch.load(output_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    val_loss, val_acc, val_auc, y_true, y_prob = validate(
        model, val_loader, criterion, device
    )
    y_pred = [1 if p > 0.5 else 0 for p in y_prob]

    print(f"\nBest model — Val Acc: {val_acc:.4f}, Val AUC: {val_auc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["normal", "occluded"]))
    print(f"\nModel saved to: {output_path}")


if __name__ == "__main__":
    main()
