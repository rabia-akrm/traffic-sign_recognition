"""
Train the Traffic Sign Recognition CNN on GTSRB dataset.

Usage:
    python train.py
"""

import os

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from config import BATCH_SIZE, EPOCHS, MODEL_DIR, MODEL_PATH
from utils.data_loader import load_training_data, split_train_test
from utils.model import build_model


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 60)
    print("Traffic Sign Recognition - CNN Training")
    print("=" * 60)

    print("\n[1/4] Loading dataset...")
    X, y, raw_labels = load_training_data()
    print(f"      Loaded {len(X)} images across {y.shape[1]} classes")

    print("\n[2/4] Splitting data (80% train / 20% test)...")
    X_train, X_test, y_train, y_test = split_train_test(X, y, raw_labels)
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n[3/4] Building CNN model...")
    model = build_model()
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print(f"\n[4/4] Training for up to {EPOCHS} epochs...")
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"\nModel saved to: {MODEL_PATH}")
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
