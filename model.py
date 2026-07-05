"""CNN model definition for traffic sign classification."""

from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential

from config import DROPOUT_RATE, IMG_SIZE, NUM_CLASSES


def build_model():
    """
    Build CNN for 43-class traffic sign recognition.

    Architecture:
        Conv2D(32) -> MaxPooling -> Conv2D(64) -> MaxPooling ->
        Flatten -> Dense(128) -> Dropout -> Dense(43, softmax)
    """
    model = Sequential(
        [
            Conv2D(
                32,
                (3, 3),
                activation="relu",
                input_shape=(IMG_SIZE, IMG_SIZE, 3),
                name="conv2d_32",
            ),
            MaxPooling2D((2, 2), name="max_pool_1"),
            Conv2D(64, (3, 3), activation="relu", name="conv2d_64"),
            MaxPooling2D((2, 2), name="max_pool_2"),
            Flatten(name="flatten"),
            Dense(128, activation="relu", name="dense_128"),
            Dropout(DROPOUT_RATE, name="dropout"),
            Dense(NUM_CLASSES, activation="softmax", name="output"),
        ],
        name="traffic_sign_cnn",
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
