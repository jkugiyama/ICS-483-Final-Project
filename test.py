import cv2

cap = cv2.VideoCapture("videos/baseline.mov")

if cap.isOpened():
    ret, frame = cap.read()

    if ret:
        print("Video loaded successfully!")
        print("Resolution:", frame.shape)
        print("FPS:", cap.get(cv2.CAP_PROP_FPS))
    else:
        print("Unable to read video frame.")
else:
    print("Unable to open video.")

cap.release()