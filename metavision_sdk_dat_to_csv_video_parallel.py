from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, List, Tuple
import subprocess
import shutil
import sys
import os

# =========================
# Configuration
# =========================
BASE_DIR = Path(r"C:\data\PropheseeData")
EVENTS_DIR = BASE_DIR / "events"
CSV_DIR = BASE_DIR / "csv"
AVI_DIR = BASE_DIR / "event_video"

FILES = [
    "family_events",
    "family_and_alone_events",
    "nesting_events",
]

METAVISION_BIN = Path(r"C:\Program Files\Prophesee\bin")
METAVISION_THIRD_PARTY_BIN = Path(r"C:\Program Files\Prophesee\third_party\bin")

METAVISION_CSV_EXE = METAVISION_BIN / "metavision_file_to_csv.exe"
METAVISION_VIDEO_EXE = METAVISION_BIN / "metavision_file_to_video.exe"


def run_command(cmd: List[str], job_name: str, env: dict) -> Tuple[str, int, str, str]:
    print("[START] {}".format(job_name))
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        shell=False,
        env=env
    )
    print("[DONE ] {} -> exit code {}".format(job_name, result.returncode))
    return job_name, result.returncode, result.stdout, result.stderr


def main() -> int:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    AVI_DIR.mkdir(parents=True, exist_ok=True)

    if not METAVISION_CSV_EXE.exists():
        raise FileNotFoundError("Missing: {}".format(METAVISION_CSV_EXE))

    if not METAVISION_VIDEO_EXE.exists():
        raise FileNotFoundError("Missing: {}".format(METAVISION_VIDEO_EXE))

    env = os.environ.copy()
    env["PATH"] = "{};{};{}".format(
        str(METAVISION_THIRD_PARTY_BIN),
        str(METAVISION_BIN),
        env.get("PATH", "")
    )

    jobs = []

    for stem in FILES:
        dat_file = EVENTS_DIR / "{}.dat".format(stem)
        csv_out = CSV_DIR / "{}_sdk.csv".format(stem)
        avi_out = AVI_DIR / "{}_sdk.avi".format(stem)

        if not dat_file.exists():
            print("[SKIP ] Missing input: {}".format(dat_file))
            continue

        jobs.append((
            [str(METAVISION_CSV_EXE), "-i", str(dat_file), "-o", str(csv_out)],
            "{} -> CSV".format(stem)
        ))
        jobs.append((
            [str(METAVISION_VIDEO_EXE), "-i", str(dat_file), "-o", str(avi_out)],
            "{} -> AVI".format(stem)
        ))

    if not jobs:
        print("No valid input .dat files found.")
        return 1

    failures = []

    with ThreadPoolExecutor(max_workers=min(12, len(jobs))) as executor:
        futures = [
            executor.submit(run_command, cmd, name, env)
            for cmd, name in jobs
        ]

        for future in as_completed(futures):
            job_name, returncode, stdout, stderr = future.result()

            if stdout.strip():
                print("\n--- STDOUT: {} ---\n{}".format(job_name, stdout))

            if stderr.strip():
                print("\n--- STDERR: {} ---\n{}".format(job_name, stderr))

            if returncode != 0:
                failures.append(job_name)

    print("\n=========================")
    if failures:
        print("Completed with failures:")
        for name in failures:
            print(" - {}".format(name))
        return 1

    print("All jobs completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())