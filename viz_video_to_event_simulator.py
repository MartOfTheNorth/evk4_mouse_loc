# Copyright (c) Prophesee S.A.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.

"""
Displays events produced by the frame-to-event simulator.
Streams either from a moving picture or a video with timestamps.
The application buffers 3 iterators:
- Image or Video Streamer
- EventSimulator
- FixedTime/CountBufferizer

and finally applies some event tensorization.
"""



import os
import time
import logging
from datetime import datetime
from multiprocessing import Pool

from metavision_core_ml.video_to_event.simulator import EventSimulator
from metavision_core.event_io.event_bufferizer import FixedCountBuffer
from metavision_core.event_io import DatWriter
from metavision_core_ml.preprocessing import viz_events
from metavision_core_ml.data.video_stream import TimedVideoStream
from metavision_core_ml.data.image_planar_motion_stream import PlanarMotionStream
import numpy as np
import cv2
import argparse


# =========================
# Logging setup
# =========================
log_file = r"C:\data\PropheseeData\events\run.log"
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
# Arg parser fix
# =========================
def parse_args(only_default_values=False):
    parser = argparse.ArgumentParser()

    if only_default_values:
        parser.add_argument('path', nargs='?', default=None)
    else:
        parser.add_argument('path')

    parser.add_argument('--n_events', type=int, default=50000)
    parser.add_argument('--height_width', nargs=2, default=None, type=int)
    parser.add_argument('--crop_image', action="store_true")
    parser.add_argument("--no_display", dest="display", action="store_false")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument('-o', "--output")
    parser.add_argument('-fps', '--override_fps', default=0, type=float)

    parser.add_argument("--Cp", default=0.15, type=float)
    parser.add_argument("--Cn", default=0.10, type=float)
    parser.add_argument("--refractory_period", default=1, type=float)
    parser.add_argument("--sigma_threshold", default=0.001, type=float)
    parser.add_argument("--cutoff_hz", default=0, type=float)
    parser.add_argument("--leak_rate_hz", default=0, type=float)
    parser.add_argument("--shot_noise_rate_hz", default=10, type=float)

    return parser.parse_args()


# =========================
# Main processing
# =========================
def main(args):
    [height, width] = [-1, -1] if args.height_width is None else args.height_width

    if os.path.splitext(args.path)[1].lower() in [".jpg", ".png"]:
        image_stream = PlanarMotionStream(args.path, height, width, args.crop_image)
    else:
        image_stream = TimedVideoStream(args.path, height, width, override_fps=args.override_fps)

    if args.height_width is None:
        height, width = image_stream.get_size()

    simu = EventSimulator(
        height, width,
        args.Cp, args.Cn,
        args.refractory_period,
        cutoff_hz=args.cutoff_hz,
        sigma_threshold=args.sigma_threshold,
        shot_noise_rate_hz=args.shot_noise_rate_hz
    )

    fixed_buffer = FixedCountBuffer(args.n_events)

    if args.output:
        writer = DatWriter(args.output, height=height, width=width)

    for img, ts in image_stream:
        total = simu.image_callback(img, ts)

        if total < args.n_events:
            continue

        events = simu.get_events()
        simu.flush_events()
        events = fixed_buffer(events)

        if not len(events):
            continue

        if args.output:
            writer.write(events)

    if args.output:
        writer.close()


# =========================
# Multiprocessing wrapper
# =========================
def process_video(path):
    pid = os.getpid()
    input_name = os.path.basename(path)

    start_time = datetime.now()
    logging.info(f"[START] {input_name} at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    t0 = time.time()

    args = parse_args(only_default_values=True)
    args.path = path
    args.display = False
    args.n_events = 200000

    # Output path
    name, _ = os.path.splitext(input_name)
    output_dir = r"C:\data\PropheseeData\events"
    os.makedirs(output_dir, exist_ok=True)

    args.output = os.path.join(output_dir, name + "_events.dat")

    # Run
    main(args)

    t1 = time.time()
    end_time = datetime.now()

    duration = t1 - t0

    logging.info(f"[END]   {input_name} at {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"[TIME]  {input_name} took {duration:.2f} seconds")


# =========================
# Entry
# =========================
if __name__ == '__main__':
    video_list = [
        r"C:\data\PropheseeData\videos\family.mp4",
        r"C:\data\PropheseeData\videos\family_and_alone.mp4",
        r"C:\data\PropheseeData\videos\nesting.mp4"
    ]

    with Pool(4) as p:
        p.map(process_video, video_list)