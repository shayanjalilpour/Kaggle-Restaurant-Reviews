"""CNN model definition and data-generator factory."""

import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_model(
    input_shape: tuple = (224, 224, 3),
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """
    Build and compile a VGG-style CNN for binary image classification.

    Architecture: 4 Conv-MaxPool blocks → Flatten → Dense(256) → Dropout → sigmoid.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(256, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(512, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(256, activation="relu"),
            Dropout(0.5),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_data_generators(
    df: pd.DataFrame,
    batch_size: int = 32,
    validation_split: float = 0.2,
    target_size: tuple = (224, 224),
):
    """
    Return (train_generator, val_generator) from a DataFrame.

    Expects df to have 'image_path' (str) and 'sentiment_encoded' (int/str) columns.
    """
    df = df.copy()
    df["sentiment_encoded"] = df["sentiment_encoded"].astype(str)

    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=validation_split,
    )

    common = dict(
        dataframe=df,
        x_col="image_path",
        y_col="sentiment_encoded",
        target_size=target_size,
        batch_size=batch_size,
        class_mode="binary",
    )

    train_gen = datagen.flow_from_dataframe(**common, subset="training")
    val_gen = datagen.flow_from_dataframe(**common, subset="validation")
    return train_gen, val_gen
