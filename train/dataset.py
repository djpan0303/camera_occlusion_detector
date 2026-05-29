"""
Camera occlusion dataset loader and data collection utilities.

Organize your data like this before training:
    data/
    ├── normal/       # Unoccluded camera frames
    │   ├── cam0_001.jpg
    │   ├── cam0_002.jpg
    │   └── ...
    └── occluded/     # Occluded camera frames
        ├── cam0_001.jpg
        ├── cam0_002.jpg
        └── ...

You can also collect data directly from ROS bags or video files using the
DataCollector class below.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
from torch.utils.data import Dataset, DataLoader
import torch
from torchvision import transforms


# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------


def get_train_transforms(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_val_transforms(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


# ---------------------------------------------------------------------------
# Single-frame dataset (for ML and CNN approaches)
# ---------------------------------------------------------------------------


class OcclusionDataset(Dataset):
    """Dataset that loads single frames labeled normal=0 / occluded=1."""

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        img_size: int = 224,
        frame_ratio: float = 0.8,
    ):
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.samples: List[Tuple[Path, int]] = []

        for label, class_dir in enumerate(["normal", "occluded"]):
            class_path = self.data_root / class_dir
            if not class_path.exists():
                continue
            for img_path in sorted(class_path.glob("*")):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    self.samples.append((img_path, label))

        if not self.samples:
            raise RuntimeError(
                f"No images found in {data_root}/normal/ or {data_root}/occluded/"
            )

        n = len(self.samples)
        split_idx = int(n * frame_ratio)

        if split == "train":
            self.samples = self.samples[:split_idx]
            self.transform = get_train_transforms(img_size)
        else:
            self.samples = self.samples[split_idx:]
            self.transform = get_val_transforms(img_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            return self.__getitem__((idx + 1) % len(self))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img), torch.tensor(label, dtype=torch.long)


# ---------------------------------------------------------------------------
# Sequence dataset (for temporal CNN+LSTM approach)
# ---------------------------------------------------------------------------


class OcclusionSequenceDataset(Dataset):
    """Returns a sequence of `seq_len` consecutive frames with one label."""

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        seq_len: int = 16,
        img_size: int = 224,
        frame_ratio: float = 0.8,
    ):
        self.data_root = Path(data_root)
        self.seq_len = seq_len
        self.img_size = img_size

        # We expect data organised as:
        #   data/sequences/normal/seq_000/*.jpg
        #   data/sequences/occluded/seq_000/*.jpg
        seq_root = self.data_root / "sequences"
        self.sequences: List[Tuple[List[Path], int]] = []

        for label, class_dir in enumerate(["normal", "occluded"]):
            class_path = seq_root / class_dir
            if not class_path.exists():
                continue
            for seq_dir in sorted(class_path.iterdir()):
                if seq_dir.is_dir():
                    frames = sorted(seq_dir.glob("*"))
                    frames = [
                        f
                        for f in frames
                        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
                    ]
                    if len(frames) >= seq_len:
                        self.sequences.append((frames[:seq_len], label))

        if not self.sequences:
            raise RuntimeError(
                f"No sequences found in {seq_root}/normal/ or {seq_root}/occluded/\n"
                f"Expected structure: sequences/<class>/<seq_id>/*.jpg\n"
                f"Each sequence dir needs >= {seq_len} frames."
            )

        n = len(self.sequences)
        split_idx = int(n * frame_ratio)

        if split == "train":
            self.sequences = self.sequences[:split_idx]
            self.transform = get_train_transforms(img_size)
        else:
            self.sequences = self.sequences[split_idx:]
            self.transform = get_val_transforms(img_size)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        frame_paths, label = self.sequences[idx]
        frames = []
        for p in frame_paths:
            img = cv2.imread(str(p))
            if img is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(self.transform(img))
        # (seq_len, C, H, W)
        frames_tensor = torch.stack(frames, dim=0)
        return frames_tensor, torch.tensor(label, dtype=torch.long)


# ---------------------------------------------------------------------------
# Data collection helper — extract frames from video / ROS bag
# ---------------------------------------------------------------------------


class DataCollector:
    """Utility to dump frames from a video file into the data/ directory."""

    def __init__(self, output_dir: str):
        self.out = Path(output_dir)
        (self.out / "normal").mkdir(parents=True, exist_ok=True)
        (self.out / "occluded").mkdir(parents=True, exist_ok=True)

    def from_video(
        self,
        video_path: str,
        label: str,
        sample_every_n: int = 5,
        max_frames: int = 2000,
    ):
        """Extract every Nth frame from a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")
        class_dir = self.out / label
        stem = Path(video_path).stem
        count, saved = 0, 0
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if count % sample_every_n == 0:
                out_path = class_dir / f"{stem}_{saved:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved += 1
            count += 1
        cap.release()
        print(f"Saved {saved} frames from {video_path} → {class_dir}")

    def from_image_dir(self, dir_path: str, label: str):
        """Copy/link all images from a directory to the dataset."""
        import shutil

        class_dir = self.out / label
        for img in Path(dir_path).glob("*"):
            if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                shutil.copy2(img, class_dir / img.name)
        print(f"Copied images from {dir_path} → {class_dir}")


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "../data"
    print(f"Checking dataset in: {data_dir}")

    try:
        ds = OcclusionDataset(data_dir, split="train")
        print(f"  Single-frame dataset: {len(ds)} samples")
        img, label = ds[0]
        print(f"  Sample shape: {img.shape}, label: {label}")

        dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
        batch, labels = next(iter(dl))
        print(f"  Batch shape: {batch.shape}, labels: {labels}")
    except RuntimeError as e:
        print(f"  Skipping single-frame check: {e}")

    try:
        ds_seq = OcclusionSequenceDataset(data_dir, split="train", seq_len=8)
        print(f"  Sequence dataset: {len(ds_seq)} sequences")
        frames, label = ds_seq[0]
        print(f"  Sequence shape: {frames.shape}, label: {label}")
    except RuntimeError as e:
        print(f"  Skipping sequence check: {e}")
