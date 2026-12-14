# Facial-Emotion-Recognition

A CNN built with TensorFlow/Keras that recognises four facial emotions: **angry**, **happy**, **sad** and **surprise**. A Streamlit web app lets you take a photo with your camera or upload a saved image. The app finds each face, draws a box around it and shows how likely each emotion is.

## Dataset

[Human Emotions Dataset with Real-World Images](https://www.kaggle.com/datasets/tasneembinmahmood/human-emotions-dataset-with-real-world-images) on Kaggle.

This project uses four of its classes: `angry`, `happy`, `sad` and `surprise` (21,580 images). The dataset is not in this repository. Download it from Kaggle and put one folder per class inside `Datasets/`, as shown below.

## Project structure

```
Facial-Emotion-Recognition/
├── Datasets/              # training images, one folder per class (not in git)
│   ├── angry/
│   ├── happy/
│   ├── sad/
│   └── surprise/
├── Model/
│   └── EmotionModel.keras # trained model used by the app
├── Notebook/
│   └── TrainModel.ipynb   # loads the data, trains and saves the model
├── src/
│   ├── app.py             # Streamlit front page
│   ├── predictor.py       # face detection + emotion prediction
│   └── EmotionDetector.py
├── requirement.txt
└── README.md
```

## Setup

Requires **Python 3.10** (TensorFlow 2.10 does not support newer versions).

```powershell
git clone https://github.com/rohit-944/Facial-Emotion-Recognition.git
cd Facial-Emotion-Recognition
python -m venv .venv
.venv\Scripts\activate
pip install -r requirement.txt
```

## Run the app

From the project folder, with the virtual environment active:

```powershell
streamlit run src\app.py
```

The app opens at http://localhost:8501. The front page has two options:

- **Select photo from device**: choose a saved `jpg`, `png`, `bmp` or `webp` image.
- **Take photo**: click **Take Photo** to capture an image from your camera. Click **Clear photo** to take another.

For each face the app shows the predicted emotion, the percentage for all four emotions, and a **Save result image** button that downloads the labelled picture. Click **← Back to options** to return to the front page.

Press `Ctrl+C` in the terminal to stop the app.

## Train the model

1. Download the [dataset](https://www.kaggle.com/datasets/tasneembinmahmood/human-emotions-dataset-with-real-world-images) and put the images in `Datasets/<class name>/`, one folder per emotion.
2. Open `Notebook/TrainModel.ipynb` and run all cells. It uses an 80/20 train/validation split, 128×128 RGB images and one-hot labels.
3. Save the model to `Model/EmotionModel.keras`:

   ```python
   model.save("../Model/EmotionModel.keras")
   ```

## Model

| Layer | Details |
|-------|---------|
| Input | 128 × 128 × 3, rescaled to 0–1 |
| Conv2D + MaxPool | 64 filters, 3×3 |
| Conv2D + MaxPool | 32 filters, 3×3 |
| Conv2D + MaxPool | 32 filters, 3×3 |
| Dense | 128, ReLU |
| Dense | 64, ReLU |
| Output | 4, softmax |

Loss: categorical cross-entropy. Optimizer: Adam.

## Notes

- The training images are tight, grayscale face crops. The app converts each detected face to grayscale and crops it the same way, but accuracy on real photos is lower than on the dataset. Clear, front-facing photos with good lighting work best.
- Retraining with data augmentation (random zoom, shift, flip) would make the model handle different crops better.
