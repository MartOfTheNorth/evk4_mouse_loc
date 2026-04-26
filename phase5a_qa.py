from pathlib import Path
import random
import cv2
import numpy as np
import pandas as pd

BASE = Path(r"C:\data\PropheseeData\phase4")
CLIP = "nesting_2min"

CENTROID_CSV = BASE / "pseudo_labels" / f"{CLIP}_centroid_labels.csv"
BBOX_CSV = BASE / "pseudo_labels" / f"{CLIP}_bbox_labels.csv"
MANIFEST_CSV = BASE / "pseudo_labels" / f"{CLIP}_manifest.csv"

RGB_DIR = BASE / "rgb_frames" / CLIP
PREVIEW_DIR = BASE / "previews" / CLIP
TENSOR_DIR = BASE / "event_tensors" / CLIP

OUT_DIR = Path(r"C:\data\PropheseeData\phase5\qa")
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_RANDOM_SAMPLES = 20


def make_polarity_vis(pol: np.ndarray) -> np.ndarray:
    pos = pol[0]
    neg = pol[1]
    h, w = pos.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 2] = np.clip(pos * 255, 0, 255).astype(np.uint8)
    img[..., 0] = np.clip(neg * 255, 0, 255).astype(np.uint8)
    return img


def make_count_vis(count_img: np.ndarray) -> np.ndarray:
    img = np.clip(count_img * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def make_voxel_vis(voxel: np.ndarray) -> np.ndarray:
    # Sum over time bins and polarity
    collapsed = voxel.sum(axis=(0, 1))
    img = collapsed
    if img.max() > 0:
        img = img / img.max()
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def draw_centroid(img: np.ndarray, cx: int, cy: int, color=(0, 255, 255)) -> np.ndarray:
    vis = img.copy()
    if cx >= 0 and cy >= 0:
        cv2.circle(vis, (cx, cy), 6, color, -1)
    return vis


def main():
    centroid_df = pd.read_csv(CENTROID_CSV)
    bbox_df = pd.read_csv(BBOX_CSV)
    manifest_df = pd.read_csv(MANIFEST_CSV)

    print("Total samples:", len(centroid_df))
    print("Valid centroid labels:", int(centroid_df["valid"].sum()))
    print("Invalid centroid labels:", int((centroid_df["valid"] == 0).sum()))
    print("Valid ratio:", float(centroid_df["valid"].mean()))

    valid_df = centroid_df[centroid_df["valid"] == 1].copy()
    if len(valid_df) == 0:
        raise RuntimeError("No valid labels found.")

    sample_ids = valid_df["sample_id"].tolist()
    random.shuffle(sample_ids)
    sample_ids = sample_ids[:NUM_RANDOM_SAMPLES]

    for sid in sample_ids:
        crow = centroid_df.iloc[sid]
        mrow = manifest_df.iloc[sid]

        rgb_path = Path(crow["rgb_frame_path"])
        preview_path = Path(crow["preview_path"])
        count_path = Path(mrow["count_tensor_path"])
        pol_path = Path(mrow["polarity_tensor_path"])
        voxel_path = Path(mrow["voxel_tensor_path"])

        rgb = cv2.imread(str(rgb_path))
        preview = cv2.imread(str(preview_path))
        count_img = np.load(count_path)
        pol = np.load(pol_path)
        voxel = np.load(voxel_path)

        cx, cy = int(crow["cx"]), int(crow["cy"])

        rgb_vis = draw_centroid(rgb, cx, cy)
        preview_vis = draw_centroid(preview, cx, cy)
        count_vis = draw_centroid(make_count_vis(count_img), cx, cy)
        pol_vis = draw_centroid(make_polarity_vis(pol), cx, cy)
        voxel_vis = draw_centroid(make_voxel_vis(voxel), cx, cy)

        row1 = np.hstack([rgb_vis, preview_vis])
        row2 = np.hstack([count_vis, pol_vis])
        canvas = np.vstack([row1, row2])

        # resize voxel to match
        voxel_vis = cv2.resize(voxel_vis, (canvas.shape[1], canvas.shape[0] // 2))
        final = np.vstack([canvas, voxel_vis])

        out_path = OUT_DIR / f"qa_sample_{sid:06d}.png"
        cv2.imwrite(str(out_path), final)

    print("Saved QA previews to:", OUT_DIR)


if __name__ == "__main__":
    main()