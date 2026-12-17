import cv2
import numpy as np
import pandas as pd
import time
import os

from collections import defaultdict, deque
from ultralytics import YOLO

VIDEO_PATH = "videos/baseline.mov"
MODEL = "yolo11n.pt"

CONFIDENCE = 0.3
IMAGE_SIZE = 640

TRACKERS = ["bytetrack.yaml", "botsort.yaml"]
FRAME_RATES = [10, 30, None]

GT_PATH = "annotations/baseline_gt.csv"

os.makedirs("results", exist_ok=True)

court = np.load("baseline_court.npy").astype(np.int32)

gt = pd.read_csv(GT_PATH)
evaluation_frames = set(gt["frame"].astype(int))

# Restrict experiments to the annotated sequence
START_FRAME = min(evaluation_frames)
END_FRAME = max(evaluation_frames)


def inside_court(x, y):
    return cv2.pointPolygonTest(
        court,
        (float(x), float(y)),
        False
    ) >= 0


def run_experiment(tracker, target_fps):

    model = YOLO(MODEL)

    cap = cv2.VideoCapture(VIDEO_PATH)

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    requested_fps = target_fps or source_fps
    requested_fps = min(requested_fps, source_fps)

    name = tracker.replace(".yaml", "")
    fps_name = target_fps if target_fps else "original"

    experiment = f"{name}_{fps_name}"

    print(f"\nRunning {experiment}")

    # Generate frames at requested sampling rate
    duration = (END_FRAME - START_FRAME) / source_fps

    sampled_frames = {
        START_FRAME + round(i * source_fps / requested_fps)
        for i in range(int(duration * requested_fps) + 1)
    }

    # All configurations must include evaluation frames
    selected_frames = sampled_frames | evaluation_frames

    selected_frames = {
        f for f in selected_frames
        if START_FRAME <= f <= END_FRAME
    }

    effective_fps = len(selected_frames) / (
        (END_FRAME - START_FRAME + 1) / source_fps
    )

    output = cv2.VideoWriter(
        f"results/{experiment}.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        effective_fps,
        (width, height)
    )

    history = defaultdict(lambda: deque(maxlen=30))

    rows = []
    processed = 0
    inference_time = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    frame_number = START_FRAME

    wall_start = time.perf_counter()

    while frame_number <= END_FRAME:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_number not in selected_frames:
            frame_number += 1
            continue

        start = time.perf_counter()

        result = model.track(
            frame,
            persist=True,
            tracker=tracker,
            classes=[0],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )[0]

        boxes = result.boxes

        if boxes is not None:
            coordinates = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()

            if boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
            else:
                ids = [-1] * len(coordinates)
        else:
            coordinates, scores, ids = [], [], []

        inference_time += time.perf_counter() - start

        for box, score, track_id in zip(
            coordinates, scores, ids
        ):

            x1, y1, x2, y2 = box

            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)

            if not inside_court(foot_x, foot_y):
                continue

            rows.append([
                frame_number,
                track_id,
                x1, y1, x2, y2,
                score,
                foot_x, foot_y
            ])

            color = (0, 255, 0)

            cv2.rectangle(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                color,
                3
            )

            cv2.putText(
                frame,
                f"ID {track_id} {score:.2f}",
                (int(x1), max(25, int(y1) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            if track_id >= 0:
                history[track_id].append(
                    (foot_x, foot_y)
                )

                points = np.array(
                    history[track_id],
                    dtype=np.int32
                ).reshape(-1, 1, 2)

                if len(points) >= 2:
                    cv2.polylines(
                        frame,
                        [points],
                        False,
                        color,
                        3
                    )

        cv2.polylines(
            frame, [court], True, (0, 255, 255), 3
        )

        output.write(frame)

        processed += 1
        frame_number += 1

    cap.release()
    output.release()

    total_time = time.perf_counter() - wall_start

    pd.DataFrame(
        rows,
        columns=[
            "frame", "track_id",
            "x1", "y1", "x2", "y2",
            "confidence", "foot_x", "foot_y"
        ]
    ).to_csv(
        f"results/{experiment}.csv",
        index=False
    )

    return {
        "experiment": experiment,
        "tracker": name,
        "requested_fps": requested_fps,
        "effective_fps": effective_fps,
        "frames_processed": processed,
        "inference_time": inference_time,
        "total_time": total_time,
        "processing_fps": (
            processed / inference_time
            if inference_time else 0
        )
    }


summary = []

for tracker in TRACKERS:
    for target_fps in FRAME_RATES:
        summary.append(
            run_experiment(tracker, target_fps)
        )

pd.DataFrame(summary).to_csv(
    "results/runtime_summary.csv",
    index=False
)

print("\nAll experiments completed.")