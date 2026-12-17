import cv2
import numpy as np

VIDEO_PATH = "videos/baseline.mov"

cap = cv2.VideoCapture(VIDEO_PATH)
ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Unable to read video")

h, w = frame.shape[:2]
scale = min(1200 / w, 750 / h, 1)

preview = cv2.resize(
    frame, (int(w * scale), int(h * scale))
)

points = []


def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])


cv2.namedWindow("Court Selection")
cv2.setMouseCallback("Court Selection", click)

while True:
    display = preview.copy()

    for x, y in points:
        cv2.circle(display, (x, y), 5, (0, 255, 0), -1)

    if len(points) >= 2:
        cv2.polylines(
            display,
            [np.array(points, dtype=np.int32)],
            len(points) >= 3,
            (0, 255, 255),
            2
        )

    cv2.imshow("Court Selection", display)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("r"):
        points.clear()

    elif key == ord("u") and points:
        points.pop()

    elif key == ord("s") and len(points) >= 3:
        polygon = np.array(points) / scale

        np.save(
            "baseline_court.npy",
            polygon.astype(np.int32)
        )

        print("Court polygon saved.")
        break

    elif key == ord("q"):
        break

cv2.destroyAllWindows()