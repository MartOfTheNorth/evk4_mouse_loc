import os
import time
import logging
from datetime import datetime
from multiprocessing import Pool, cpu_count

import numpy as np
import cv2

from metavision_core.event_io import EventsIterator


# =========================
# CONFIG
# =========================
INPUT_DIR = r"C:\data\PropheseeData\events"
OUTPUT_DIR = r"C:\data\PropheseeData\events"

NUM_WORKERS = max(1, int(cpu_count() * 0.8))  # ~80% CPU

log_file = os.path.join(OUTPUT_DIR, "convert.log")
os.makedirs(os.path.dirname(log_file), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PID %(process)d] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)


# =========================
# PROCESS ONE FILE
# =========================
def process_dat(dat_path):
    input_name = os.path.basename(dat_path)
    name, _ = os.path.splitext(input_name)

    start_time = datetime.now()
    t0 = time.time()

    logging.info(f"[START] {input_name}")

    csv_path = os.path.join(OUTPUT_DIR, name + ".csv")
    video_path = os.path.join(OUTPUT_DIR, name + "_event.mp4")

    try:
        mv_it = EventsIterator(dat_path)
        height, width = mv_it.get_size()

        # =========================
        # Writers
        # =========================
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_path, fourcc, 30, (width, height))

        csv_file = open(csv_path, "w", buffering=1_000_000)
        csv_file.write("t,x,y,p\n")

        frame = np.zeros((height, width, 3), dtype=np.uint8)

        frame_time = 0
        frame_interval = 33333  # ~30 FPS
        total_events = 0

        # =========================
        # MAIN LOOP (OPTIMIZED)
        # =========================
        for events in mv_it:
            if len(events) == 0:
                continue

            total_events += len(events)

            # ===== CSV (fast write) =====
            csv_lines = "\n".join(
                f"{t},{x},{y},{p}"
                for t, x, y, p in zip(events['t'], events['x'], events['y'], events['p'])
            )
            csv_file.write(csv_lines + "\n")

            # ===== VIDEO (vectorized) =====
            xs = events['x'].astype(np.int32)
            ys = events['y'].astype(np.int32)
            ps = events['p']

            pos_mask = ps > 0
            neg_mask = ~pos_mask

            frame[ys[pos_mask], xs[pos_mask]] = (0, 255, 0)
            frame[ys[neg_mask], xs[neg_mask]] = (0, 0, 255)

            if events['t'][-1] - frame_time > frame_interval:
                video_writer.write(frame)
                frame[:] = 0
                frame_time = events['t'][-1]

        # =========================
        # CLEANUP
        # =========================
        csv_file.close()
        video_writer.release()

    except Exception as e:
        logging.error(f"[ERROR] {input_name} - {str(e)}")
        return

    t1 = time.time()
    end_time = datetime.now()

    logging.info(f"[END]   {input_name}")
    logging.info(f"[EVENTS] {input_name}: {total_events:,} events")
    logging.info(
        f"[TIME]  {input_name} | Start: {start_time} | End: {end_time} | Duration: {t1 - t0:.2f}s\n"
    )


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    dat_list = [
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if f.endswith(".dat")
    ]

    logging.info(f"Found {len(dat_list)} files")
    logging.info(f"Using {NUM_WORKERS} workers (~80% CPU)")

    with Pool(NUM_WORKERS) as p:
        p.map(process_dat, dat_list)