import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture("videos/baseline.mov")

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        classes=[0],  # Person class
        conf=0.3,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("Player Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()