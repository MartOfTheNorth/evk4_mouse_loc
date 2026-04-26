from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from typing import Optional, Tuple


# =========================
# Inputs
# =========================
RGB_VIDEO_PATH = Path(r"C:\data\PropheseeData\videos\nesting_2min.mp4")
EVENT_AVI_PATH = Path(r"C:\data\PropheseeData\events_2min\nesting_2min_events_video.avi")
EVENT_CSV_PATH = Path(r"C:\data\PropheseeData\events_2min\nesting_2min_events.csv")
EVENT_HDF5_PATH = Path(r"C:\data\PropheseeData\events_2min\nesting_2min_events.hdf5")  # reserved for future use

# =========================
# Output structure
# =========================
BASE_OUT = Path(r"C:\data\PropheseeData\phase4")
RGB_FRAMES_DIR = BASE_OUT / "rgb_frames" / "nesting_2min"
PSEUDO_LABELS_DIR = BASE_OUT / "pseudo_labels"
EVENT_TENSORS_DIR = BASE_OUT / "event_tensors" / "nesting_2min"
PREVIEWS_DIR = BASE_OUT / "previews" / "nesting_2min"
SPLITS_DIR = BASE_OUT / "splits"

# =========================
# Parameters
# =========================
CLIP_NAME = "nesting_2min"
LABEL_FPS = 10
WINDOW_MS = 100
VOXEL_BINS = 5
MIN_BLOB_AREA = 300
MAX_FRAMES_TO_PROCESS = None  # set to e.g. 30 for debugging


def ensure_dirs():
    for d in [
        RGB_FRAMES_DIR,
        PSEUDO_LABELS_DIR,
        EVENT_TENSORS_DIR / "count",
        EVENT_TENSORS_DIR / "polarity",
        EVENT_TENSORS_DIR / "voxel",
        PREVIEWS_DIR,
        SPLITS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def load_event_csv(csv_path: Path):
    print(f"Loading event CSV: {csv_path}")

    # Metavision CSV format here: no header, order is x, y, p, t
    df = pd.read_csv(csv_path, header=None, names=["x", "y", "p", "t"])

    if df.shape[1] != 4:
        raise ValueError(
            f"Expected 4 columns in event CSV, got {df.shape[1]}. "
            f"First rows:\n{df.head()}"
        )

    df["x"] = df["x"].astype(np.int32)
    df["y"] = df["y"].astype(np.int32)
    df["p"] = df["p"].astype(np.int8)
    df["t"] = df["t"].astype(np.int64)

    width = int(df["x"].max()) + 1
    height = int(df["y"].max()) + 1

    print(f"Loaded {len(df)} events. Resolution: {width} x {height}")
    print(df.head())

    return df, width, height


def normalize_array(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    vmax = float(arr.max())
    if vmax > 0:
        arr /= vmax
    return arr


def detect_mouse_from_rgb(frame_bgr: np.ndarray) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int, int, int]], np.ndarray]:
    """
    Baseline pseudo-label detector from RGB video.
    Returns:
      centroid: (cx, cy) or None
      bbox: (x, y, w, h) or None
      vis: visualization frame
    """
    vis = frame_bgr.copy()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # Smooth noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Try to find darker foreground blobs
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    best_idx = None
    best_score = -1e18
    h, w = gray.shape

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_BLOB_AREA:
            continue

        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[i]

        # Prefer larger blobs near center
        center_penalty = ((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2) ** 0.5
        aspect_penalty = abs((bw / max(bh, 1)) - 1.5) * 20.0
        score = area - 0.3 * center_penalty - aspect_penalty

        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx is None:
        return None, None, vis

    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    cx, cy = centroids[best_idx]
    cx, cy = int(round(cx)), int(round(cy))

    cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
    cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1)
    cv2.putText(vis, f"({cx},{cy})", (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return (cx, cy), (x, y, bw, bh), vis


def build_count_image(events: pd.DataFrame, height: int, width: int) -> np.ndarray:
    img = np.zeros((height, width), dtype=np.float32)
    if len(events) == 0:
        return img

    xs = events["x"].to_numpy()
    ys = events["y"].to_numpy()
    np.add.at(img, (ys, xs), 1.0)
    return normalize_array(img)


def build_polarity_frame(events: pd.DataFrame, height: int, width: int) -> np.ndarray:
    frame = np.zeros((2, height, width), dtype=np.float32)
    if len(events) == 0:
        return frame

    pos = events[events["p"] > 0]
    neg = events[events["p"] <= 0]

    if len(pos) > 0:
        np.add.at(frame[0], (pos["y"].to_numpy(), pos["x"].to_numpy()), 1.0)

    if len(neg) > 0:
        np.add.at(frame[1], (neg["y"].to_numpy(), neg["x"].to_numpy()), 1.0)

    return normalize_array(frame)


def build_voxel_grid(events: pd.DataFrame, height: int, width: int, bins: int) -> np.ndarray:
    voxel = np.zeros((bins, 2, height, width), dtype=np.float32)
    if len(events) == 0:
        return voxel

    t0 = int(events["t"].min())
    t1 = int(events["t"].max())

    if t1 == t0:
        tbins = np.zeros(len(events), dtype=np.int32)
    else:
        tnorm = (events["t"].to_numpy() - t0) / float(t1 - t0)
        tbins = np.clip((tnorm * bins).astype(np.int32), 0, bins - 1)

    xs = events["x"].to_numpy()
    ys = events["y"].to_numpy()
    ps = (events["p"].to_numpy() > 0).astype(np.int32)

    for i in range(len(events)):
        voxel[tbins[i], ps[i], ys[i], xs[i]] += 1.0

    return normalize_array(voxel)


def extract_labels_and_tensors(event_df: pd.DataFrame, width: int, height: int):
    cap = cv2.VideoCapture(str(RGB_VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open RGB video: {RGB_VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise RuntimeError("Could not read FPS from RGB video.")

    stride = max(1, int(round(fps / LABEL_FPS)))
    print(f"RGB FPS: {fps:.3f}, label FPS: {LABEL_FPS}, stride: {stride}")

    centroid_records = []
    bbox_records = []
    manifest_records = []

    frame_idx = 0
    sample_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % stride == 0:
            timestamp_ms = int(round((frame_idx / fps) * 1000.0))
            timestamp_us = timestamp_ms * 1000

            centroid, bbox, vis = detect_mouse_from_rgb(frame)

            rgb_frame_name = f"frame_{sample_idx:06d}.png"
            preview_name = f"preview_{sample_idx:06d}.png"

            cv2.imwrite(str(RGB_FRAMES_DIR / rgb_frame_name), frame)
            cv2.imwrite(str(PREVIEWS_DIR / preview_name), vis)

            valid = 1 if centroid is not None else 0

            if centroid is not None:
                cx, cy = centroid
            else:
                cx, cy = -1, -1

            if bbox is not None:
                x, y, bw, bh = bbox
                xmin, ymin, xmax, ymax = x, y, x + bw, y + bh
            else:
                xmin = ymin = xmax = ymax = -1

            centroid_records.append({
                "sample_id": sample_idx,
                "clip": CLIP_NAME,
                "frame_idx": frame_idx,
                "timestamp_ms": timestamp_ms,
                "t_end_us": timestamp_us,
                "cx": cx,
                "cy": cy,
                "valid": valid,
                "rgb_frame_path": str(RGB_FRAMES_DIR / rgb_frame_name),
                "preview_path": str(PREVIEWS_DIR / preview_name),
            })

            bbox_records.append({
                "sample_id": sample_idx,
                "clip": CLIP_NAME,
                "frame_idx": frame_idx,
                "timestamp_ms": timestamp_ms,
                "t_end_us": timestamp_us,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "valid": valid,
                "rgb_frame_path": str(RGB_FRAMES_DIR / rgb_frame_name),
                "preview_path": str(PREVIEWS_DIR / preview_name),
            })

            # Event alignment window [t - WINDOW_MS, t]
            t1 = timestamp_us
            t0 = max(0, t1 - WINDOW_MS * 1000)
            window_events = event_df[(event_df["t"] >= t0) & (event_df["t"] <= t1)]

            count_img = build_count_image(window_events, height, width)
            polarity_frame = build_polarity_frame(window_events, height, width)
            voxel_grid = build_voxel_grid(window_events, height, width, VOXEL_BINS)

            count_path = EVENT_TENSORS_DIR / "count" / f"sample_{sample_idx:06d}.npy"
            polarity_path = EVENT_TENSORS_DIR / "polarity" / f"sample_{sample_idx:06d}.npy"
            voxel_path = EVENT_TENSORS_DIR / "voxel" / f"sample_{sample_idx:06d}.npy"

            np.save(count_path, count_img)
            np.save(polarity_path, polarity_frame)
            np.save(voxel_path, voxel_grid)

            manifest_records.append({
                "sample_id": sample_idx,
                "clip": CLIP_NAME,
                "frame_idx": frame_idx,
                "timestamp_ms": timestamp_ms,
                "t_start_us": t0,
                "t_end_us": t1,
                "count_tensor_path": str(count_path),
                "polarity_tensor_path": str(polarity_path),
                "voxel_tensor_path": str(voxel_path),
                "valid": valid,
            })

            if sample_idx % 10 == 0:
                print(f"Processed sample {sample_idx}, frame {frame_idx}, time {timestamp_ms} ms, valid={valid}")

            sample_idx += 1

            if MAX_FRAMES_TO_PROCESS is not None and sample_idx >= MAX_FRAMES_TO_PROCESS:
                break

        frame_idx += 1

    cap.release()

    centroid_df = pd.DataFrame(centroid_records)
    bbox_df = pd.DataFrame(bbox_records)
    manifest_df = pd.DataFrame(manifest_records)

    centroid_csv = PSEUDO_LABELS_DIR / f"{CLIP_NAME}_centroid_labels.csv"
    bbox_csv = PSEUDO_LABELS_DIR / f"{CLIP_NAME}_bbox_labels.csv"
    manifest_csv = PSEUDO_LABELS_DIR / f"{CLIP_NAME}_manifest.csv"

    centroid_df.to_csv(centroid_csv, index=False)
    bbox_df.to_csv(bbox_csv, index=False)
    manifest_df.to_csv(manifest_csv, index=False)

    print("\nSaved:")
    print(centroid_csv)
    print(bbox_csv)
    print(manifest_csv)

    return centroid_df, bbox_df, manifest_df


def make_splits(manifest_df: pd.DataFrame):
    n = len(manifest_df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_ids = manifest_df.iloc[:train_end]["sample_id"].tolist()
    val_ids = manifest_df.iloc[train_end:val_end]["sample_id"].tolist()
    test_ids = manifest_df.iloc[val_end:]["sample_id"].tolist()

    split_map = {
        "train.txt": train_ids,
        "val.txt": val_ids,
        "test.txt": test_ids,
    }

    for name, ids in split_map.items():
        out_path = SPLITS_DIR / name
        with open(out_path, "w", encoding="utf-8") as f:
            for sid in ids:
                f.write(f"{sid}\n")

    print("\nSaved splits:")
    print(SPLITS_DIR / "train.txt")
    print(SPLITS_DIR / "val.txt")
    print(SPLITS_DIR / "test.txt")


def main():
    ensure_dirs()
    event_df, width, height = load_event_csv(EVENT_CSV_PATH)
    centroid_df, bbox_df, manifest_df = extract_labels_and_tensors(event_df, width, height)
    make_splits(manifest_df)

    print("\nDone.")
    print(f"Total samples: {len(manifest_df)}")
    print(f"Valid centroid labels: {int(centroid_df['valid'].sum())}")
    print(f"Invalid centroid labels: {int((centroid_df['valid'] == 0).sum())}")


if __name__ == "__main__":
    main()