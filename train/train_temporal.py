"""
Temporal model: CNN feature extractor + LSTM for frame-sequence classification.

This approach uses multiple consecutive frames to detect occlusion,
leveraging temporal information (sudden scene change, motion cessation, etc.).

The model:
    1. A shared CNN (MobileNetV3 trunk) extracts per-frame features
    2. A 2-layer BiLSTM processes the feature sequence
    3. A classifier head outputs normal/occluded

Usage:
    python train_temporal.py --data_dir ../data --epochs 40 --seq_len 16

Data organisation:
    data/sequences/normal/seq_000/*.jpg   (>= seq_len frames per sequence)
    data/sequences/occluded/seq_000/*.jpg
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import OcclusionSequenceDataset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class OcclusionTemporalModel(nn.Module):
    """CNN + BiLSTM temporal occlusion detector."""

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        freeze_cnn: bool = False,
    ):
        super().__init__()
        # Shared CNN backbone
        cnn = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.cnn = nn.Sequential(
            cnn.features,  # (N, 960, 7, 7)
            nn.AdaptiveAvgPool2d(1),  # (N, 960, 1, 1)
        )
        self.cnn_feat_dim = 960

        if freeze_cnn:
            for p in self.cnn.parameters():
                p.requires_grad = False

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=self.cnn_feat_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out = hidden_dim * 2  # bidirectional

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: (B, seq_len, C, H, W)
        B, T, C, H, W = x.shape

        # CNN per-frame
        x = x.view(B * T, C, H, W)
        feats = self.cnn(x)  # (B*T, 960, 1, 1)
        feats = feats.view(B, T, -1)  # (B, T, 960)

        # LSTM
        lstm_out, _ = self.lstm(feats)  # (B, T, hidden*2)

        # Take the last timestep's output
        out = lstm_out[:, -1, :]  # (B, hidden*2)

        return self.classifier(out)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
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
    for sequences, labels in tqdm(loader, desc="Training", leave=False):
        sequences, labels = sequences.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * sequences.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += sequences.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_labels, all_probs = [], []
    for sequences, labels in tqdm(loader, desc="Validating", leave=False):
        sequences, labels = sequences.to(device), labels.to(device)
        outputs = model(sequences)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * sequences.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += sequences.size(0)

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
    parser = argparse.ArgumentParser(description="Train temporal occlusion detector")
    parser.add_argument("--data_dir", default="../data")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--lstm_layers", type=int, default=2)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--freeze_cnn",
        action="store_true",
        help="Freeze CNN backbone (faster training)",
    )
    parser.add_argument("--output", default="../models/temporal_best.pth")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # 1. Datasets
    train_ds = OcclusionSequenceDataset(
        args.data_dir, split="train", seq_len=args.seq_len, img_size=args.img_size
    )
    val_ds = OcclusionSequenceDataset(
        args.data_dir, split="val", seq_len=args.seq_len, img_size=args.img_size
    )
    print(f"Train sequences: {len(train_ds)}, Val sequences: {len(val_ds)}")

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
    model = OcclusionTemporalModel(
        num_classes=2,
        hidden_dim=args.hidden_dim,
        num_layers=args.lstm_layers,
        freeze_cnn=args.freeze_cnn,
    )
    model = model.to(device)

    # 3. Loss & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    early_stop = EarlyStopping(patience=10)

    # 4. Training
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
