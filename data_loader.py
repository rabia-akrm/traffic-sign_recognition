"""Load and preprocess GTSRB traffic sign images."""

import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from config import IMG_SIZE, NUM_CLASSES, RANDOM_STATE, TEST_SPLIT, TRAIN_DIR


def _read_image(path):
    """Read, resize, and normalize a single RGB image."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype("float32") / 255.0


def load_training_data():
    """Load labeled images from GTSRB Train folder."""
    if not os.path.isdir(TRAIN_DIR):
        raise FileNotFoundError(
            f"Training data not found at: {TRAIN_DIR}\n"
            "Download GTSRB and extract it to data/GTSRB/Train/"
        )

    images, labels = [], []

    for class_id in range(NUM_CLASSES):
        class_folder = os.path.join(TRAIN_DIR, f"{class_id:05d}")
        if not os.path.isdir(class_folder):
            continue

        for img_name in sorted(os.listdir(class_folder)):
            if not img_name.lower().endswith((".ppm", ".png", ".jpg", ".jpeg")):
                continue

            img_path = os.path.join(class_folder, img_name)
            images.append(_read_image(img_path))
            labels.append(class_id)

    if not images:
        raise ValueError(f"No training images found in {TRAIN_DIR}")

    X = np.array(images, dtype="float32")
    y = to_categorical(np.array(labels), num_classes=NUM_CLASSES)
    return X, y, np.array(labels)


def split_train_test(X, y, raw_labels):
    """Split data into 80% training and 20% testing."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SPLIT,
        random_state=RANDOM_STATE,
        stratify=raw_labels,
    )
