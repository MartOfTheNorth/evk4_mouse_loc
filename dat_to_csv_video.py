import os
import time
import logging
from datetime import datetime
from multiprocessing import Pool

import numpy as np
import cv2

from metavision_core.event_io import EventsIterator


# =========================
# Logging setup
# =========================
log_file = r"C:\data\PropheseeData\events\convert.log"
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
# Convert one DAT file
# =========================
def process_dat(dat_path):
    input_name = os.path.basename(dat_path)
    name, _ = os.path.splitext(input_name)

    start_time = datetime.now()
    logging.info(f"[START] {input_name}")

    t0 = time.time()

    # Output paths
    out_dir = r"C:\data\PropheseeData\events"
    csv_path = os.path.join(out_dir, name + ".csv")
    video_path = os.path.join(out_dir, name + "_event.mp4")

    # === Read events ===
    mv_it = EventsIterator(dat_path)

    height, width = mv_it.get_size()

    # === Video writer ===
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(video_path, fourcc, 30, (width, height))

    # === CSV file ===
    csv_file = open(csv_path, "w")
    csv_file.write("t,x,y,p\n")

    frame = np.zeros((height, width, 3), dtype=np.uint8)

    frame_time = 0
    frame_interval = 33333  # ~30 FPS in microseconds

    for events in mv_it:
        if len(events) == 0:
            continue

        # === Write CSV ===
        for e in events:
            csv_file.write(f"{e['t']},{e['x']},{e['y']},{e['p']}\n")

        # === Draw events ===
        for e in events:
            x, y = int(e['x']), int(e['y'])
            if e['p'] > 0:
                frame[y, x] = (0, 255, 0)   # positive → green
            else:
                frame[y, x] = (0, 0, 255)   # negative → red

        # === Write frame periodically ===
        if events['t'][-1] - frame_time > frame_interval:
            video_writer.write(frame)
            frame[:] = 0
            frame_time = events['t'][-1]

    csv_file.close()
    video_writer.release()

    t1 = time.time()
    end_time = datetime.now()

    logging.info(f"[END]   {input_name}")
    logging.info(f"[TIME]  {input_name} took {t1 - t0:.2f} sec\n")


# =========================
# Main
# =========================
if __name__ == "__main__":

    dat_list = [
        r"C:\data\PropheseeData\events\family_events.dat",
        r"C:\data\PropheseeData\events\family_and_alone_events.dat",
        r"C:\data\PropheseeData\events\nesting_events.dat"
    ]

    with Pool(3) as p:
        p.map(process_dat, dat_list)