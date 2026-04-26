from pathlib import Path
import json
import math
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# Config
# =========================
BASE = Path(r"C:\data\PropheseeData\phase4")
PHASE5_BASE = Path(r"C:\data\PropheseeData\phase5")
CLIP = "nesting_2min"

# REPRESENTATION = "polarity"   # "count", "polarity", "voxel"
# REPRESENTATION = "count"   # "count", "polarity", "voxel"
REPRESENTATION = "voxel"   # "count", "polarity", "voxel"

BATCH_SIZE = 8
NUM_EPOCHS = 15
LR = 1e-3
SEED = 42
NUM_WORKERS = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CENTROID_CSV = BASE / "pseudo_labels" / f"{CLIP}_centroid_labels.csv"
MANIFEST_CSV = BASE / "pseudo_labels" / f"{CLIP}_manifest.csv"
TRAIN_SPLIT = BASE / "splits" / "train.txt"
VAL_SPLIT = BASE / "splits" / "val.txt"
TEST_SPLIT = BASE / "splits" / "test.txt"

MODEL_DIR = PHASE5_BASE / "models"
LOG_DIR = PHASE5_BASE / "logs"
METRICS_DIR = PHASE5_BASE / "metrics"
PREVIEW_DIR = PHASE5_BASE / "previews"

for d in [MODEL_DIR, LOG_DIR, METRICS_DIR, PREVIEW_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split_ids(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


class EventTensorDataset(Dataset):
    def __init__(self, split_ids, representation: str):
        self.centroid_df = pd.read_csv(CENTROID_CSV)
        self.manifest_df = pd.read_csv(MANIFEST_CSV)
        self.representation = representation

        merged = self.centroid_df.merge(self.manifest_df, on=["sample_id", "clip", "frame_idx", "timestamp_ms", "t_end_us", "valid"])
        merged = merged[merged["valid"] == 1].copy()
        merged = merged[merged["sample_id"].isin(split_ids)].copy()
        merged = merged.sort_values("sample_id").reset_index(drop=True)

        self.df = merged

        # infer image size from one tensor
        sample_path = self._tensor_path(self.df.iloc[0])
        arr = np.load(sample_path)
        if representation == "count":
            _, self.H, self.W = 1, arr.shape[0], arr.shape[1]
            self.channels = 1
        elif representation == "polarity":
            self.channels, self.H, self.W = arr.shape
        elif representation == "voxel":
            self.channels = arr.shape[0] * arr.shape[1]
            self.H, self.W = arr.shape[2], arr.shape[3]
        else:
            raise ValueError(f"Unknown representation: {representation}")

    def _tensor_path(self, row):
        if self.representation == "count":
            return Path(row["count_tensor_path"])
        elif self.representation == "polarity":
            return Path(row["polarity_tensor_path"])
        elif self.representation == "voxel":
            return Path(row["voxel_tensor_path"])
        raise ValueError(self.representation)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        arr = np.load(self._tensor_path(row)).astype(np.float32)

        if self.representation == "count":
            arr = arr[None, :, :]
        elif self.representation == "voxel":
            # [bins, pol, H, W] -> [bins*pol, H, W]
            arr = arr.reshape(-1, arr.shape[2], arr.shape[3])

        x = torch.from_numpy(arr)

        cx = float(row["cx"])
        cy = float(row["cy"])

        # normalize coordinates to [0,1]
        target = torch.tensor([cx / self.W, cy / self.H], dtype=torch.float32)

        meta = {
            "sample_id": int(row["sample_id"]),
            "cx": cx,
            "cy": cy,
        }
        return x, target, meta


class SmallCNN(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Sigmoid(),  # normalized cx, cy
        )

    def forward(self, x):
        x = self.features(x)
        x = self.head(x)
        return x


def compute_pixel_error(pred, target, W, H):
    pred_px = pred.clone()
    target_px = target.clone()

    pred_px[:, 0] *= W
    pred_px[:, 1] *= H
    target_px[:, 0] *= W
    target_px[:, 1] *= H

    err = torch.sqrt(((pred_px - target_px) ** 2).sum(dim=1))
    return err


def train_one_epoch(model, loader, optimizer, criterion, device, W, H):
    model.train()
    total_loss = 0.0
    total_err = 0.0
    total_n = 0

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()

        err = compute_pixel_error(pred.detach(), y.detach(), W, H)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_err += err.mean().item() * bs
        total_n += bs

    return total_loss / total_n, total_err / total_n


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device, W, H):
    model.eval()
    total_loss = 0.0
    total_err = 0.0
    total_n = 0

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)
        loss = criterion(pred, y)
        err = compute_pixel_error(pred, y, W, H)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_err += err.mean().item() * bs
        total_n += bs

    return total_loss / total_n, total_err / total_n


def main():
    set_seed(SEED)

    train_ids = load_split_ids(TRAIN_SPLIT)
    val_ids = load_split_ids(VAL_SPLIT)

    train_ds = EventTensorDataset(train_ids, REPRESENTATION)
    val_ds = EventTensorDataset(val_ids, REPRESENTATION)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = SmallCNN(train_ds.channels).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.SmoothL1Loss()

    history = []
    best_val_err = float("inf")

    model_path = MODEL_DIR / f"centroid_cnn_{REPRESENTATION}_best.pt"
    log_path = LOG_DIR / f"centroid_cnn_{REPRESENTATION}_history.json"

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_err = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, train_ds.W, train_ds.H)
        val_loss, val_err = eval_one_epoch(model, val_loader, criterion, DEVICE, train_ds.W, train_ds.H)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_err_px": train_err,
            "val_loss": val_loss,
            "val_err_px": val_err,
        }
        history.append(row)

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} train_err={train_err:.2f}px | "
              f"val_loss={val_loss:.4f} val_err={val_err:.2f}px")

        if val_err < best_val_err:
            best_val_err = val_err
            torch.save({
                "model_state": model.state_dict(),
                "representation": REPRESENTATION,
                "channels": train_ds.channels,
                "W": train_ds.W,
                "H": train_ds.H,
            }, model_path)

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("Saved best model to:", model_path)
    print("Saved history to:", log_path)


if __name__ == "__main__":
    main()