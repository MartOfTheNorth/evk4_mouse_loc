from pathlib import Path
import subprocess
import sys
import os

BASE_DIR = Path(r"C:\data\PropheseeData")
EVENTS_DIR = BASE_DIR / "events"
CSV_DIR = BASE_DIR / "csv"
AVI_DIR = BASE_DIR / "event_video"

CSV_DIR.mkdir(parents=True, exist_ok=True)
AVI_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "family_events",
    "family_and_alone_events",
    "nesting_events",
]

METAVISION_BIN = Path(r"C:\Program Files\Prophesee\bin")
CSV_EXE = METAVISION_BIN / "metavision_file_to_csv.exe"
VIDEO_EXE = METAVISION_BIN / "metavision_file_to_video.exe"


def run(cmd, env=None):
    print("\nRUN:")
    print(" ".join('"{}"'.format(c) if " " in c else c for c in cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print("EXIT CODE:", result.returncode)

    if result.stdout.strip():
        print("\nSTDOUT:\n{}".format(result.stdout))

    if result.stderr.strip():
        print("\nSTDERR:\n{}".format(result.stderr))

    return result.returncode


def main():
    if not CSV_EXE.exists():
        print("Missing:", CSV_EXE)
        return 1

    if not VIDEO_EXE.exists():
        print("Missing:", VIDEO_EXE)
        return 1

    env = os.environ.copy()

    existing_path = env.get("PATH", "")
    env["PATH"] = str(METAVISION_BIN) + ";" + existing_path

    failures = []

    for stem in FILES:
        dat_file = EVENTS_DIR / "{}.dat".format(stem)
        csv_out = CSV_DIR / "{}_sdk.csv".format(stem)
        avi_out = AVI_DIR / "{}_sdk.avi".format(stem)

        if not dat_file.exists():
            print("\nSKIP missing input:", dat_file)
            continue

        rc = run(
            [str(CSV_EXE), "-i", str(dat_file), "-o", str(csv_out)],
            env=env
        )
        if rc != 0:
            failures.append("{} -> CSV".format(stem))
            continue

        rc = run(
            [str(VIDEO_EXE), "-i", str(dat_file), "-o", str(avi_out)],
            env=env
        )
        if rc != 0:
            failures.append("{} -> AVI".format(stem))

    print("\n=========================")
    if failures:
        print("Failures:")
        for f in failures:
            print(" -", f)
        return 1

    print("All jobs completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())