from pathlib import Path
import cv2

INPUT_VIDEO = Path(r"C:\data\PropheseeData\videos\nesting.mp4")
OUTPUT_VIDEO = Path(r"C:\data\PropheseeData\videos\nesting_2min.mp4")
MAX_SECONDS = 120


def main():
    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {INPUT_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise RuntimeError("Could not read FPS from input video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_to_write = int(round(fps * MAX_SECONDS))

    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

    written = 0
    while written < total_frames_to_write:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1

    cap.release()
    writer.release()

    print(f"Done.")
    print(f"Output: {OUTPUT_VIDEO}")
    print(f"FPS: {fps}")
    print(f"Frames written: {written}")
    print(f"Approx duration: {written / fps:.2f} sec")


if __name__ == "__main__":
    main()