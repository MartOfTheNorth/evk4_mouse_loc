from pathlib import Path
import time
import logging
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ========================
# PATH CONFIG
# ========================
BASE = Path(r"C:\data\PropheseeData\phase4")
PHASE5_BASE = Path(r"C:\data\PropheseeData\phase5")
CLIP = "nesting_2min"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8

CENTROID_CSV = BASE / "pseudo_labels" / f"{CLIP}_centroid_labels.csv"
MANIFEST_CSV = BASE / "pseudo_labels" / f"{CLIP}_manifest.csv"
TEST_SPLIT = BASE / "splits" / "test.txt"

MODEL_DIR = PHASE5_BASE / "models"
METRICS_DIR = PHASE5_BASE / "metrics"
PREVIEW_DIR = PHASE5_BASE / "previews"
LOG_DIR = PHASE5_BASE / "logs"

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ========================
# LOGGING SETUP
# ========================
LOG_FILE = LOG_DIR / f"phase5_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ========================
# UTIL
# ========================
def load_split_ids(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


# ========================
# DATASET
# ========================
class EventTensorDataset(Dataset):
    def __init__(self, split_ids, representation: str):
        self.centroid_df = pd.read_csv(CENTROID_CSV)
        self.manifest_df = pd.read_csv(MANIFEST_CSV)
        self.representation = representation

        merged = self.centroid_df.merge(
            self.manifest_df,
            on=["sample_id", "clip", "frame_idx", "timestamp_ms", "t_end_us", "valid"]
        )

        merged = merged[merged["valid"] == 1]
        merged = merged[merged["sample_id"].isin(split_ids)]
        merged = merged.sort_values("sample_id").reset_index(drop=True)

        self.df = merged

        sample_path = self._tensor_path(self.df.iloc[0])
        arr = np.load(sample_path)

        if representation == "count":
            self.channels = 1
            self.H, self.W = arr.shape
        elif representation == "polarity":
            self.channels, self.H, self.W = arr.shape
        else:  # voxel
            self.channels = arr.shape[0] * arr.shape[1]
            self.H, self.W = arr.shape[2], arr.shape[3]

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
            arr = arr.reshape(-1, arr.shape[2], arr.shape[3])

        x = torch.from_numpy(arr)

        target = torch.tensor([
            row["cx"] / self.W,
            row["cy"] / self.H
        ], dtype=torch.float32)

        meta = {
            "sample_id": int(row["sample_id"]),
            "cx": float(row["cx"]),
            "cy": float(row["cy"]),
            "preview_path": row["preview_path"],
        }

        return x, target, meta


# ========================
# MODEL
# ========================
class SmallCNN(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 5, 2, 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(self.features(x))


# ========================
# EVALUATION
# ========================
@torch.no_grad()
def evaluate_representation(representation: str):
    start_time = time.time()
    logger.info(f"START evaluation: {representation}")

    test_ids = load_split_ids(TEST_SPLIT)
    ds = EventTensorDataset(test_ids, representation)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    ckpt_path = MODEL_DIR / f"centroid_cnn_{representation}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    model = SmallCNN(ds.channels).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    errors = []
    preview_count = 0

    for batch_idx, (x, y, metas) in enumerate(loader):
        x = x.to(DEVICE)
        pred = model(x).cpu()

        for i in range(x.size(0)):
            px = float(pred[i, 0]) * ds.W
            py = float(pred[i, 1]) * ds.H
            tx = float(y[i, 0]) * ds.W
            ty = float(y[i, 1]) * ds.H

            err = ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5
            errors.append(err)

            if preview_count < 20:
                preview_img = cv2.imread(metas["preview_path"][i])
                if preview_img is not None:
                    cv2.circle(preview_img, (int(tx), int(ty)), 6, (0, 255, 255), -1)
                    cv2.circle(preview_img, (int(px), int(py)), 6, (255, 0, 255), -1)

                    out_path = PREVIEW_DIR / f"{representation}_{int(metas['sample_id'][i]):06d}.png"
                    cv2.imwrite(str(out_path), preview_img)
                    preview_count += 1

        if batch_idx % 10 == 0:
            logger.info(f"{representation} | batch {batch_idx}/{len(loader)} | samples={len(errors)}")

    total_time = time.time() - start_time

    logger.info(f"END evaluation: {representation} | time={total_time:.2f}s")

    return {
        "representation": representation,
        "num_samples": len(errors),
        "mean_err_px": float(np.mean(errors)),
        "median_err_px": float(np.median(errors)),
        "std_err_px": float(np.std(errors)),
        "time_sec": total_time,
    }


# ========================
# MAIN
# ========================
def main():
    global_start = time.time()
    logger.info("===== PHASE 5 START =====")

    reps = ["count", "polarity", "voxel"]
    rows = []

    for rep in reps:
        result = evaluate_representation(rep)
        rows.append(result)
        logger.info(f"FINISHED {rep}")

    out_csv = METRICS_DIR / "cnn_representation_comparison.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    total_time = time.time() - global_start

    logger.info("===== PHASE 5 COMPLETE =====")
    logger.info(f"Total runtime: {total_time:.2f}s")
    logger.info(f"Saved metrics: {out_csv}")
    logger.info(f"Log file: {LOG_FILE}")


if __name__ == "__main__":
    main()