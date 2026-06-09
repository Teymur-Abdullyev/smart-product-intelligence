"""
models.py
=========
Model builders shared across milestones. For Milestone 1 (tabular) this module
provides:
  * a rating-band helper for the classification variant,
  * scikit-learn baselines (the rubric requires a simple baseline first),
  * a configurable Keras MLP for regression or classification.

Later milestones will extend this file (CNNs, embedding models, etc.).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# Rating bands (classification variant of M1)
# --------------------------------------------------------------------------- #
RATING_BAND_EDGES = (3.5, 4.5)  # -> "low" (<3.5), "mid" [3.5,4.5), "high" (>=4.5)
RATING_BAND_LABELS = ("low", "mid", "high")


def to_rating_band(value: float) -> str:
    """Map a continuous average rating to a coarse band label."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    if value < RATING_BAND_EDGES[0]:
        return RATING_BAND_LABELS[0]
    if value < RATING_BAND_EDGES[1]:
        return RATING_BAND_LABELS[1]
    return RATING_BAND_LABELS[2]


# --------------------------------------------------------------------------- #
# Baselines (scikit-learn)
# --------------------------------------------------------------------------- #
def build_tabular_baseline(task: str = "regression"):
    """Return a simple, fast baseline estimator.

    regression     -> LinearRegression
    classification -> LogisticRegression (multinomial)
    """
    if task == "regression":
        from sklearn.linear_model import LinearRegression

        return LinearRegression()
    if task == "classification":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=1000, class_weight="balanced")
    raise ValueError(f"Unknown task: {task!r}")


# --------------------------------------------------------------------------- #
# Keras MLP
# --------------------------------------------------------------------------- #
def build_tabular_mlp(
    input_dim: int,
    task: str = "regression",
    n_classes: Optional[int] = None,
    hidden: Sequence[int] = (128, 64),
    dropout: float = 0.3,
    l2: float = 1e-4,
    lr: float = 1e-3,
):
    """Build & compile a small MLP for tabular data.

    Parameters
    ----------
    input_dim : int
        Number of input features after preprocessing.
    task : {"regression", "classification"}
    n_classes : int | None
        Required when ``task == "classification"``.
    hidden : sequence of int
        Hidden-layer widths.
    dropout, l2, lr : float
        Regularization and learning-rate hyper-parameters.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    inputs = keras.Input(shape=(input_dim,), name="features")
    x = inputs
    for i, units in enumerate(hidden):
        x = layers.Dense(
            units,
            activation="relu",
            kernel_regularizer=regularizers.l2(l2),
            name=f"dense_{i}",
        )(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Dropout(dropout, name=f"drop_{i}")(x)

    if task == "regression":
        outputs = layers.Dense(1, name="rating")(x)
        loss = "mse"
        metrics = ["mae", keras.metrics.RootMeanSquaredError(name="rmse")]
    elif task == "classification":
        if not n_classes:
            raise ValueError("n_classes is required for classification")
        outputs = layers.Dense(n_classes, activation="softmax", name="band")(x)
        loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]
    else:
        raise ValueError(f"Unknown task: {task!r}")

    model = keras.Model(inputs, outputs, name=f"tabular_mlp_{task}")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=metrics)
    return model


# --------------------------------------------------------------------------- #
# Computer-vision models (Milestone 2)
# --------------------------------------------------------------------------- #
def build_small_cnn(input_shape=(160, 160, 3), n_classes: int = 3, lr: float = 1e-3):
    """A small CNN trained from scratch (the M2 'baseline' deep model)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),
            layers.Conv2D(32, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation="relu", padding="same"),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.Dense(n_classes, activation="softmax"),
        ],
        name="small_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_transfer_cnn(
    input_shape=(160, 160, 3),
    n_classes: int = 3,
    fine_tune: bool = False,
    lr: float = 1e-3,
):
    """Transfer learning from a pretrained MobileNetV2 backbone.

    ``fine_tune=False`` => pure feature extraction (frozen base).
    ``fine_tune=True``  => unfreeze the top of the base for fine-tuning.
    Inputs are expected in [0, 1]; preprocessing is applied inside the model.
    """
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    base = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    base.trainable = fine_tune
    if fine_tune:
        for layer in base.layers[:-30]:  # keep most layers frozen
            layer.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(255.0)(inputs)          # undo [0,1] -> [0,255]
    x = preprocess_input(x)                       # MobileNetV2's own scaling
    x = base(x, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="mobilenetv2_transfer")
    model.compile(
        optimizer=keras.optimizers.Adam(lr if not fine_tune else lr / 10),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
