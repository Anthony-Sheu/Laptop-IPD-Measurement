import cv2
import math
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision



base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

cam = cv2.VideoCapture(0)
ipd_hist = []
while cam.isOpened():
    ret, frame = cam.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    timestamp = int(time.time() * 1000)
    res = detector.detect_for_video(mp_image, timestamp)

    if res.face_landmarks:
        landmarks = res.face_landmarks[0]
        h, w, _ = frame.shape

        def toPx(idx):
            return (int(landmarks[idx].x * w), int(landmarks[idx].y * h))  

        left_pupil = toPx(468)
        right_pupil = toPx(473)
        left_iris_w = math.dist(toPx(469), toPx(471))
        right_iris_w = math.dist(toPx(474), toPx(476))
        avg_iris_px = (left_iris_w + right_iris_w)/2.0

        if avg_iris_px > 0:
            ipd_px = math.dist(left_pupil, right_pupil)
            ipd_mm = (ipd_px / avg_iris_px) * 11.7
            ipd_hist.append(ipd_mm)
            if (len(ipd_hist) > 15):
                ipd_hist.pop(0)
            smooth_ipd = sum(ipd_hist) / len(ipd_hist)

        cv2.circle(frame, left_pupil, 3, (0, 255, 0), -1)
        cv2.circle(frame, right_pupil, 3, (0, 255, 0), -1)
        cv2.line(frame, left_pupil, right_pupil, (255, 200, 0), 1)
        cv2.putText(
            frame,
            f"IPD: {smooth_ipd:.2f}mm",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
    cv2.imshow('IPD Measurement (Press q to quit)', frame)
    if (cv2.waitKey(1) & 0xFF == ord('q')):
        break

cam.release()
cv2.destroyAllWindows()
detector.close()