import os
from typing import List

import tensorflow as tf

IMG_HEIGHT = 64
IMG_WIDTH = 512


def save_vocab(vocab: List[str], model_dir: str) -> str:
    os.makedirs(model_dir, exist_ok=True)
    vocab_path = os.path.join(model_dir, "vocab.txt")
    with open(vocab_path, "w", encoding="utf-8") as handle:
        for ch in vocab:
            handle.write(f"{ch}\n")
    return vocab_path


def load_vocab(model_dir: str) -> List[str]:
    vocab_path = os.path.join(model_dir, "vocab.txt")
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Missing vocab file: {vocab_path}")
    with open(vocab_path, "r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle if line.rstrip("\n")]


def build_htr_model(num_classes: int, dropout_rate: float = 0.2, l2_reg: float = 1e-4) -> tf.keras.Model:
    """Build improved HTR model with configurable regularization.

    Args:
        num_classes: number of output classes (including CTC blank)
        dropout_rate: dropout to apply after conv/dense blocks (0 to disable)
        l2_reg: L2 regularization factor (0 to disable)
    """
    inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="image")

    # Conv Block 1: 64 filters
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu",
                                kernel_regularizer=tf.keras.regularizers.l2(l2_reg) if l2_reg else None)(inputs)
    x = tf.keras.layers.LayerNormalization()(x)
    if dropout_rate:
        x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.MaxPool2D(pool_size=(2, 2))(x)

    # Conv Block 2: 128 filters
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu",
                                kernel_regularizer=tf.keras.regularizers.l2(l2_reg) if l2_reg else None)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    if dropout_rate:
        x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.MaxPool2D(pool_size=(2, 2))(x)

    # Conv Block 3: 256 filters (double)
    x = tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu",
                                kernel_regularizer=tf.keras.regularizers.l2(l2_reg) if l2_reg else None)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    if dropout_rate:
        x = tf.keras.layers.Dropout(dropout_rate)(x)
    
    x = tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu",
                                kernel_regularizer=tf.keras.regularizers.l2(l2_reg) if l2_reg else None)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    if dropout_rate:
        x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.MaxPool2D(pool_size=(2, 1))(x)

    # Conv Block 4: 512 filters with batch norm
    x = tf.keras.layers.Conv2D(512, 3, padding="same", activation="relu",
                                kernel_regularizer=tf.keras.regularizers.l2(l2_reg) if l2_reg else None)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    if dropout_rate:
        x = tf.keras.layers.Dropout(min(0.5, dropout_rate + 0.1))(x)
    x = tf.keras.layers.MaxPool2D(pool_size=(2, 1))(x)

    # Reshape for sequence
    downsample_width = IMG_WIDTH // 4
    downsample_height = IMG_HEIGHT // 16
    x = tf.keras.layers.Reshape((downsample_width, downsample_height * 512))(x)

    # Dense layer with regularization
    x = tf.keras.layers.Dense(256, activation="relu",
                               kernel_regularizer=tf.keras.regularizers.l2(l2_reg) if l2_reg else None)(x)
    if dropout_rate:
        x = tf.keras.layers.Dropout(dropout_rate + 0.1)(x)

    # Bidirectional LSTM layers with dropout
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True, dropout=dropout_rate if dropout_rate else 0.0, recurrent_dropout=0.0)
    )(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True, dropout=dropout_rate if dropout_rate else 0.0, recurrent_dropout=0.0)
    )(x)

    # Output layer returns raw logits for CTC loss / decoding.
    outputs = tf.keras.layers.Dense(num_classes, activation=None, name="logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="htr_model")
