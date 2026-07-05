"""Project configuration for Traffic Sign Recognition."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data", "GTSRB")
TRAIN_DIR = os.path.join(DATA_DIR, "Train")

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "traffic_sign_cnn.keras")

IMG_SIZE = 30
NUM_CLASSES = 43
TEST_SPLIT = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 20
DROPOUT_RATE = 0.5
