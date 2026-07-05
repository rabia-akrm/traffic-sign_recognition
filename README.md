
# Traffic Sign Recognition Using CNN

Automatically recognize and classify traffic signs from images using a **Convolutional Neural Network (CNN)** trained on the **GTSRB** (German Traffic Sign Recognition Benchmark) dataset.

---

## Project Overview

| Item | Detail |
|------|--------|
| **Type** | Supervised Learning |
| **Dataset** | GTSRB — 39,000+ images, 43 classes |
| **Model** | CNN (TensorFlow/Keras) |
| **Input** | 30×30 RGB images |
| **Output** | Sign name + action + confidence |
| **Test Accuracy** | 99.64% |

---

## Project Structure

```
Traffic_sign_recognition/
├── app.py                 # Streamlit web app (upload & predict)
├── train.py               # Train the CNN model
├── predict.py             # Predict from command line
├── config.py              # Settings (paths, epochs, image size)
├── requirements.txt       # Python dependencies
├── utils/
│   ├── data_loader.py     # Load and preprocess GTSRB data
│   ├── model.py           # CNN architecture
│   └── sign_names.py      # All 43 sign names (English + Urdu)
├── data/GTSRB/Train/      # Dataset (00000 to 00042 folders)
└── models/
    └── traffic_sign_cnn.keras   # Trained model
```

---

## CNN Architecture

| Layer | Description |
|-------|-------------|
| Input | 30×30×3 RGB image |
| Conv2D (32 filters) | Detects edges, lines, corners |
| MaxPooling | Reduces dimensions |
| Conv2D (64 filters) | Detects shapes, symbols, arrows |
| MaxPooling | Further reduction |
| Flatten | Converts to 1D vector |
| Dense (128) | Learns feature relationships |
| Dropout (0.5) | Prevents overfitting |
| Dense (43) + Softmax | 43 traffic sign classes |

**Training:** Adam optimizer, Categorical Crossentropy, 20 epochs, batch size 32.

---

## Setup

### 1. Install dependencies

```powershell
cd D:\Traffic_sign_recognition
python -m pip install -r requirements.txt
```

### 2. Dataset

Download GTSRB and extract to:

```
data/GTSRB/Train/
├── 00000/
├── 00001/
├── ...
└── 00042/
```

**Download links:**
- Official: https://benchmark.ini.rub.de/gtsrb_dataset.html
- Kaggle: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

---

## Usage

### Train the model

```powershell
python train.py
```

Output:
- Model saved to `models/traffic_sign_cnn.keras`
- Test accuracy printed in terminal

### Predict (command line)

```powershell
python predict.py data\GTSRB\Train\00025\00025_00000.ppm
```

Output:
```
Sign (Urdu):     Road work — sadak ka kaam
Sign (English):  Road work
Kya Karna Hai:   Slow down — aage road construction hai.
Confidence:      100.00%
Class ID:        25
```

### Web app (Streamlit)

```powershell
python -m streamlit run app.py
```

Open browser → upload traffic sign image → get sign name, action, and confidence.

---

## Results

| Metric | Value |
|--------|-------|
| Training images | 39,209 |
| Train/Test split | 80% / 20% |
| Epochs | 20 |
| **Test Accuracy** | **99.64%** |
| Test Loss | 0.0204 |

---

## All 43 Traffic Sign Classes

| Class | Sign Name |
|-------|-----------|
| 0 | Speed limit (20 km/h) |
| 1 | Speed limit (30 km/h) |
| 2 | Speed limit (50 km/h) |
| 3 | Speed limit (60 km/h) |
| 4 | Speed limit (70 km/h) |
| 5 | Speed limit (80 km/h) |
| 6 | End of speed limit (80 km/h) |
| 7 | Speed limit (100 km/h) |
| 8 | Speed limit (120 km/h) |
| 9 | No passing |
| 10 | No passing for vehicles over 3.5 tons |
| 11 | Right-of-way at next intersection |
| 12 | Priority road |
| 13 | Yield / Give way |
| 14 | Stop |
| 15 | No vehicles |
| 16 | Vehicles over 3.5 tons prohibited |
| 17 | No entry |
| 18 | General caution |
| 19 | Dangerous curve to the left |
| 20 | Dangerous curve to the right |
| 21 | Double curve |
| 22 | Bumpy road |
| 23 | Slippery road |
| 24 | Road narrows on the right |
| 25 | Road work |
| 26 | Traffic signals |
| 27 | Pedestrians |
| 28 | Children crossing |
| 29 | Bicycles crossing |
| 30 | Beware of ice/snow |
| 31 | Wild animals crossing |
| 32 | End of all speed and passing limits |
| 33 | Turn right ahead |
| 34 | Turn left ahead |
| 35 | Ahead only |
| 36 | Go straight or right |
| 37 | Go straight or left |
| 38 | Keep right |
| 39 | Keep left |
| 40 | Roundabout mandatory |
| 41 | End of no passing |
| 42 | End of no passing for vehicles over 3.5 tons |

---

## Deploy Online (Streamlit Cloud)

1. Push to GitHub (include `app.py`, `models/traffic_sign_cnn.keras`, `utils/`, `config.py`, `requirements.txt`)
2. Do **not** push the dataset (`data/` folder is too large)
3. Go to https://share.streamlit.io
4. Connect GitHub repo → Main file: `app.py` → Deploy

---

## Applications

- Autonomous vehicles
- Advanced Driver Assistance Systems (ADAS)
- Smart transportation and traffic monitoring
- Driver safety alerts

---

## Technologies Used

- Python 3.12
- TensorFlow / Keras
- OpenCV
- NumPy
- scikit-learn
- Streamlit

---

## License

Educational project. GTSRB dataset has its own usage terms — see the [official benchmark site](https://benchmark.ini.rub.de/gtsrb_dataset.html).

