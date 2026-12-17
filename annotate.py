import cv2
import os
import csv

VIDEO_PATH = "videos/baseline.mov"
OUTPUT = "annotations/baseline_gt.csv"

START_SECOND = 5
DURATION = 3
ANNOTATION_FPS = 10

os.makedirs("annotations", exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

frame_numbers = sorted(set(
    round((START_SECOND + i / ANNOTATION_FPS) * fps)
    for i in range(DURATION * ANNOTATION_FPS)
))

rows = []

for frame_number in frame_numbers:

    if frame_number >= total_frames:
        break

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()

    if not ret:
        continue

    h, w = frame.shape[:2]
    scale = min(1200 / w, 750 / h, 1)

    display = cv2.resize(
        frame, (int(w * scale), int(h * scale))
    )

    print(f"\nAnnotating frame {frame_number}")

    frame_rows = []

    for player_id in range(1, 7):

        preview = display.copy()

        cv2.putText(
            preview,
            f"Select Player {player_id}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        x, y, bw, bh = cv2.selectROI(
            "Annotation",
            preview,
            showCrosshair=True,
            fromCenter=False
        )

        # Skip player if not visible
        if bw == 0 or bh == 0:
            continue

        frame_rows.append([
            frame_number,
            player_id,
            x / scale,
            y / scale,
            (x + bw) / scale,
            (y + bh) / scale
        ])

        cv2.rectangle(
            display,
            (x, y),
            (x + bw, y + bh),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            str(player_id),
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    rows.extend(frame_rows)

    # Save after every completed frame
    with open(OUTPUT, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "frame", "track_id",
            "x1", "y1", "x2", "y2"
        ])

        writer.writerows(rows)

    print(f"Saved frame {frame_number}")

cap.release()
cv2.destroyAllWindows()

print("Annotations saved:", OUTPUT)