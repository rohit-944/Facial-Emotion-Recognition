"""Face detection and emotion prediction shared by the Streamlit app."""

from pathlib import Path

import cv2
import numpy as np

from tensorflow.keras.models import load_model

MODEL_PATH = Path(__file__).resolve().parent.parent / "Model" / "EmotionModel.keras"

# Same order as train_ds.class_names in Notebook/TrainModel.ipynb
CLASS_NAMES = ["angry", "happy", "sad", "surprise"]
IMG_SIZE = (128, 128)


class EmotionPredictor:
    def __init__(self, model_path=MODEL_PATH):
        self.model = load_model(model_path)
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.face_detector.empty():
            raise RuntimeError("Could not load face detector")

    def _prepare(self, gray_face):
        # Training images are grayscale face crops loaded as 3-channel RGB.
        face = cv2.cvtColor(gray_face, cv2.COLOR_GRAY2RGB)
        face = cv2.resize(face, IMG_SIZE)
        # The model has its own Rescaling(1/255) layer, so pass 0-255 pixels.
        return face.astype("float32")

    def predict(self, frame_bgr, min_face=60):
        """Detect faces in a BGR image.

        Returns (annotated BGR image, list of results). Each result is a dict
        with the face box, the top label and the probability of every class.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face)
        )

        annotated = frame_bgr.copy()
        if len(faces) == 0:
            return annotated, []

        batch = np.stack([self._prepare(gray[y : y + h, x : x + w]) for x, y, w, h in faces])
        all_probs = self.model.predict(batch, verbose=0)

        results = []
        thickness = max(2, annotated.shape[1] // 400)
        for (x, y, w, h), probs in zip(faces, all_probs):
            idx = int(np.argmax(probs))
            label = CLASS_NAMES[idx]
            results.append(
                {
                    "box": (int(x), int(y), int(w), int(h)),
                    "label": label,
                    "confidence": float(probs[idx]),
                    "probs": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
                }
            )

            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), thickness)
            cv2.putText(
                annotated,
                f"{label} {probs[idx] * 100:.0f}%",
                (x, max(y - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.7, w / 200),
                (0, 255, 255),
                thickness,
            )

        return annotated, results
