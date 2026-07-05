"""
Predict traffic sign class from an image and show the result.

Usage:
    python predict.py path/to/image.ppm
"""

import os
import sys

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from config import IMG_SIZE, MODEL_PATH
from utils.sign_names import get_sign_action, get_sign_name


def predict(image_path):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}\nTrain first: python train.py"
        )

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    original = cv2.imread(image_path)
    if original is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    model = load_model(MODEL_PATH)
    probabilities = model.predict(img, verbose=0)[0]
    class_id = int(np.argmax(probabilities))
    confidence = float(probabilities[class_id] * 100)

    return original, class_id, confidence


def show_result(image, class_id, confidence):
    """Display image with prediction text."""
    display = image.copy()
    label = f"{get_sign_name(class_id, urdu=True)} ({confidence:.0f}%)"

    cv2.rectangle(display, (0, 0), (display.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(
        display,
        label,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Traffic Sign Prediction", display)
    print("\nImage window opened. Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.ppm")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        image, class_id, confidence = predict(image_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    print(f"\nImage: {image_path}")
    print(f"Sign (Urdu): {get_sign_name(class_id, urdu=True)}")
    print(f"Sign (English): {get_sign_name(class_id, urdu=False)}")
    print(f"Kya Karna Hai: {get_sign_action(class_id, urdu=True)}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Class ID: {class_id}")

    show_result(image, class_id, confidence)


if __name__ == "__main__":
    main()
