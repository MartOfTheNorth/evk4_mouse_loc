from pathlib import Path
import json
import random
import time
import logging
from datetime import datetime
import os

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import snntorch as snn
from snntorch import surrogate


# =========================
# CPU / Thread Settings
# =========================
CPU_THREADS = 4
torch.set_num_threads(CPU_THREADS)
torch.set_num_interop_threads(max(1, CPU_THREADS // 2))

# =========================
# Config
# Change REPRESENTATION manually each run:
# "count", "polarity", or "voxel"
# =========================
BASE = Path(r"C:\data\PropheseeData\phase4")
PHASE5_BASE = Path(r"C:\data\PropheseeData\phase5")
CLIP = "nesting_2min"

# REPRESENTATION = "count"
# REPRESENTATION = "polarity"
REPRESENTATION = "voxel"

BATCH_SIZE = 1
NUM_EPOCHS = 5
LR = 1e-3
SEED = 42
NUM_WORKERS = 0
TIME_STEPS = 5
USE_AMP = False
DEVICE = "cpu"

RESIZE_W = 240
RESIZE_H = 135

CENTROID_CSV = BASE / "pseudo_labels" / f"{CLIP}_centroid_labels.csv"
MANIFEST_CSV = BASE / "pseudo_labels" / f"{CLIP}_manifest.csv"
TRAIN_SPLIT = BASE / "splits" / "train.txt"
VAL_SPLIT = BASE / "splits" / "val.txt"
TEST_SPLIT = BASE / "splits" / "test.txt"

MODEL_DIR = PHASE5_BASE / "models"
LOG_DIR = PHASE5_BASE / "logs"
METRICS_DIR = PHASE5_BASE / "metrics"

for d in [MODEL_DIR, LOG_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def setup_logger(representation: str):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"centroid_snn_{representation}_cpu_{timestamp}.log"

    logger = logging.getLogger(f"phase5_snn_{representation}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger, log_path


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split_ids(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


class SNNEventDataset(Dataset):
    def __init__(self, split_ids, representation="polarity", time_steps=5):
        self.centroid_df = pd.read_csv(CENTROID_CSV)
        self.manifest_df = pd.read_csv(MANIFEST_CSV)
        self.representation = representation
        self.time_steps = time_steps

        merged = self.centroid_df.merge(
            self.manifest_df,
            on=["sample_id", "clip", "frame_idx", "timestamp_ms", "t_end_us", "valid"]
        )
        merged = merged[merged["valid"] == 1].copy()
        merged = merged[merged["sample_id"].isin(split_ids)].copy()
        merged = merged.sort_values("sample_id").reset_index(drop=True)
        self.df = merged

        if len(self.df) == 0:
            raise RuntimeError("Dataset is empty after filtering valid samples and split ids.")

        sample = self._load_representation(self.df.iloc[0])

        if sample.ndim == 2:
            self.channels = 1
            self.H, self.W = sample.shape
        elif sample.ndim == 3:
            self.channels, self.H, self.W = sample.shape
        elif sample.ndim == 4:
            self.channels = sample.shape[0] * sample.shape[1]
            self.H, self.W = sample.shape[2], sample.shape[3]
        else:
            raise ValueError(f"Unexpected tensor shape: {sample.shape}")

    def _load_representation(self, row):
        if self.representation == "count":
            arr = np.load(Path(row["count_tensor_path"])).astype(np.float32)
        elif self.representation == "polarity":
            arr = np.load(Path(row["polarity_tensor_path"])).astype(np.float32)
        elif self.representation == "voxel":
            arr = np.load(Path(row["voxel_tensor_path"])).astype(np.float32)
        else:
            raise ValueError(f"Unknown representation: {self.representation}")
        return arr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        arr = self._load_representation(row)

        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim == 4:
            arr = arr.reshape(-1, arr.shape[2], arr.shape[3])

        resized = []
        for c in range(arr.shape[0]):
            ch = cv2.resize(arr[c], (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_AREA)
            resized.append(ch)
        arr = np.stack(resized, axis=0).astype(np.float32)

        arr = np.repeat(arr[None, ...], self.time_steps, axis=0)

        x = torch.from_numpy(arr)
        y = torch.tensor([row["cx"] / self.W, row["cy"] / self.H], dtype=torch.float32)
        return x, y


class SimpleSNN(nn.Module):
    def __init__(self, in_channels, H, W):
        super().__init__()
        beta = 0.9
        spike_grad = surrogate.fast_sigmoid()

        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Sigmoid(),
        )

    def forward(self, x):
        _, T, _, _, _ = x.shape

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()

        spk_sum = None

        for t in range(T):
            xt = x[:, t]

            cur1 = self.conv1(xt)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.conv2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            cur3 = self.conv3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)

            if spk_sum is None:
                spk_sum = spk3
            else:
                spk_sum = spk_sum + spk3

        spk_avg = spk_sum / T
        pooled = self.pool(spk_avg)
        out = self.fc(pooled)
        return out


def compute_pixel_error(pred, target, W, H):
    pred_px = pred.clone()
    target_px = target.clone()

    pred_px[:, 0] *= W
    pred_px[:, 1] *= H
    target_px[:, 0] *= W
    target_px[:, 1] *= H

    err = torch.sqrt(((pred_px - target_px) ** 2).sum(dim=1))
    return err


def train_or_eval(model, loader, optimizer, criterion, device, W, H, logger=None, representation="", epoch=0, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_err = 0.0
    total_n = 0

    num_batches = len(loader)

    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device)
        y = y.to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            pred = model(x)
            loss = criterion(pred, y)

            if train:
                loss.backward()
                optimizer.step()

        err = compute_pixel_error(pred.detach(), y.detach(), W, H)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_err += err.mean().item() * bs
        total_n += bs

        if logger is not None and (batch_idx % 50 == 0 or batch_idx == 1 or batch_idx == num_batches):
            mode = "train" if train else "eval"
            logger.info(
                f"[{representation}] Epoch {epoch:02d} | {mode} batch {batch_idx}/{num_batches} | "
                f"batch_loss={loss.item():.4f} batch_err={err.mean().item():.2f}px"
            )

    return total_loss / total_n, total_err / total_n


def main():
    representation = REPRESENTATION
    logger, log_path = setup_logger(representation)

    start_dt = datetime.now()
    start_time = time.time()

    logger.info("Phase 5E/5F SNN training started")
    logger.info(f"Start time: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Representation: {representation}")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"CPU threads: {CPU_THREADS}")
    logger.info(f"Batch size: {BATCH_SIZE}")
    logger.info(f"Epochs: {NUM_EPOCHS}")
    logger.info(f"Learning rate: {LR}")
    logger.info(f"Time steps: {TIME_STEPS}")
    logger.info(f"AMP enabled: {USE_AMP}")

    set_seed(SEED)

    train_ids = load_split_ids(TRAIN_SPLIT)
    val_ids = load_split_ids(VAL_SPLIT)
    test_ids = load_split_ids(TEST_SPLIT)

    train_ds = SNNEventDataset(train_ids, representation, TIME_STEPS)
    val_ds = SNNEventDataset(val_ids, representation, TIME_STEPS)
    test_ds = SNNEventDataset(test_ids, representation, TIME_STEPS)

    logger.info(f"Train samples: {len(train_ds)}")
    logger.info(f"Val samples: {len(val_ds)}")
    logger.info(f"Test samples: {len(test_ds)}")
    logger.info(f"Original tensor shape: [T={TIME_STEPS}, C={train_ds.channels}, H={train_ds.H}, W={train_ds.W}]")
    logger.info(f"Resized input shape: [T={TIME_STEPS}, C={train_ds.channels}, H={RESIZE_H}, W={RESIZE_W}]")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        persistent_workers=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=False
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        persistent_workers=False
    )

    model = SimpleSNN(train_ds.channels, RESIZE_H, RESIZE_W).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.SmoothL1Loss()

    history = []
    best_val_err = float("inf")
    model_path = MODEL_DIR / f"centroid_snn_{representation}_best.pt"
    history_json_path = LOG_DIR / f"centroid_snn_{representation}_history.json"

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_err = train_or_eval(
            model, train_loader, optimizer, criterion,
            DEVICE, train_ds.W, train_ds.H,
            logger=logger, representation=representation, epoch=epoch, train=True
        )
        val_loss, val_err = train_or_eval(
            model, val_loader, optimizer, criterion,
            DEVICE, train_ds.W, train_ds.H,
            logger=logger, representation=representation, epoch=epoch, train=False
        )

        epoch_sec = time.time() - epoch_start

        row = {
            "epoch": epoch,
            "representation": representation,
            "train_loss": train_loss,
            "train_err_px": train_err,
            "val_loss": val_loss,
            "val_err_px": val_err,
            "epoch_sec": epoch_sec,
        }
        history.append(row)

        logger.info(
            f"[{representation}] Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_err={train_err:.2f}px | "
            f"val_loss={val_loss:.4f} val_err={val_err:.2f}px | "
            f"epoch_time={epoch_sec:.2f}s"
        )

        if val_err < best_val_err:
            best_val_err = val_err
            torch.save({
                "model_state": model.state_dict(),
                "W": train_ds.W,
                "H": train_ds.H,
                "channels": train_ds.channels,
                "time_steps": TIME_STEPS,
                "representation": representation,
                "resize_w": RESIZE_W,
                "resize_h": RESIZE_H,
            }, model_path)
            logger.info(f"[{representation}] New best model saved: {model_path} with val_err={val_err:.2f}px")

    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    logger.info(f"[{representation}] Training history saved: {history_json_path}")

    ckpt = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])

    test_loss, test_err = train_or_eval(
        model, test_loader, optimizer, criterion,
        DEVICE, train_ds.W, train_ds.H,
        logger=logger, representation=representation, epoch=NUM_EPOCHS, train=False
    )

    metrics = {
        "model": f"centroid_snn_{representation}",
        "device": DEVICE,
        "representation": representation,
        "batch_size": BATCH_SIZE,
        "epochs": NUM_EPOCHS,
        "time_steps": TIME_STEPS,
        "resize_w": RESIZE_W,
        "resize_h": RESIZE_H,
        "test_loss": test_loss,
        "test_mean_err_px": test_err,
        "best_val_err_px": best_val_err,
    }

    out_metrics = METRICS_DIR / f"centroid_snn_{representation}_test_metrics.json"
    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    end_dt = datetime.now()
    elapsed_sec = time.time() - start_time

    logger.info(f"[{representation}] Test loss: {test_loss:.4f}")
    logger.info(f"[{representation}] Test mean error: {test_err:.2f}px")
    logger.info(f"[{representation}] Metrics saved: {out_metrics}")
    logger.info(f"[{representation}] End time: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"[{representation}] Elapsed time: {elapsed_sec:.2f} sec ({elapsed_sec / 60:.2f} min)")
    logger.info(f"[{representation}] Log file: {log_path}")
    logger.info(f"[{representation}] Phase 5E/5F SNN training finished")


if __name__ == "__main__":
    main()