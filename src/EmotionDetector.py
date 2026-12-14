from pathlib import Path

import cv2
import numpy as np

from tensorflow.keras.models import load_model

HERE = Path(__file__).resolve().parent
model = load_model(HERE.parent / "Model" / "EmotionModel.keras")

# Same order as train_ds.class_names in TrainModel.ipynb
CLASS_NAMES = ["angry", "happy", "sad", "surprise"]
IMG_SIZE = (128, 128)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if face_detector.empty():
    raise RuntimeError("Could not load face detector")

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    for x, y, w, h in faces:
        # Training images are grayscale face crops loaded as 3-channel RGB.
        face = gray[y : y + h, x : x + w]
        face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
        face = cv2.resize(face, IMG_SIZE)
        face = np.expand_dims(face.astype("float32"), axis=0)

        # The model has its own Rescaling(1/255) layer, so pass 0-255 pixels.
        probs = model.predict(face, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = f"{CLASS_NAMES[idx]} {probs[idx] * 100:.0f}%"

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x, max(y - 10, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )

    cv2.imshow("Facial Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
