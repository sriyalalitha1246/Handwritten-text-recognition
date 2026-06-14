import argparse
import csv
import os
import random
from typing import List, Tuple

import tensorflow as tf

from htr.model import IMG_HEIGHT, IMG_WIDTH, build_htr_model, save_vocab


def load_csv(csv_path: str) -> List[Tuple[str, str]]:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_path = row.get("image_path")
            text = row.get("text")
            if not image_path or not text:
                continue
            if not os.path.exists(image_path):
                continue
            rows.append((image_path, text))
    return rows


def build_vocab(rows: List[Tuple[str, str]]) -> List[str]:
    chars = set()
    for _, text in rows:
        chars.update(list(text))
    return sorted(chars)


def build_table(vocab: List[str]) -> tf.lookup.StaticHashTable:
    keys = tf.constant(vocab)
    values = tf.range(len(vocab), dtype=tf.int64)
    initializer = tf.lookup.KeyValueTensorInitializer(keys, values)
    return tf.lookup.StaticHashTable(initializer, default_value=-1)


def preprocess_sample(table, image_path, text):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=1, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize_with_pad(image, IMG_HEIGHT, IMG_WIDTH)

    chars = tf.strings.unicode_split(text, "UTF-8")
    labels = table.lookup(chars)
    labels = tf.cast(labels, tf.int32)
    label_len = tf.shape(labels)[0]
    label_len = tf.expand_dims(label_len, axis=0)

    return {"image": image, "label": labels, "label_len": label_len}


def build_dataset(rows, vocab, batch_size, shuffle):
    table = build_table(vocab)
    paths = [row[0] for row in rows]
    texts = [row[1] for row in rows]

    dataset = tf.data.Dataset.from_tensor_slices((paths, texts))
    if shuffle:
        dataset = dataset.shuffle(min(1000, len(rows)))

    dataset = dataset.map(
        lambda path, text: preprocess_sample(table, path, text),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.padded_batch(
        batch_size,
        padded_shapes={
            "image": [IMG_HEIGHT, IMG_WIDTH, 1],
            "label": [None],
            "label_len": [1],
        },
        padding_values={
            "image": tf.constant(0, dtype=tf.float32),
            "label": tf.constant(0, dtype=tf.int32),
            "label_len": tf.constant(0, dtype=tf.int32),
        },
    )

    dataset = dataset.map(
        lambda batch: (batch, tf.zeros_like(batch["label_len"], dtype=tf.float32)),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


def build_training_model(base_model: tf.keras.Model) -> tf.keras.Model:
    labels = tf.keras.Input(shape=(None,), dtype="int32", name="label")
    label_len = tf.keras.Input(shape=(1,), dtype="int32", name="label_len")

    y_pred = base_model.output
    batch_size = tf.shape(y_pred)[0]
    time_steps = tf.shape(y_pred)[1]
    input_len = tf.fill([batch_size, 1], time_steps)

    loss = tf.keras.layers.Lambda(
        lambda args: tf.keras.backend.ctc_batch_cost(*args)
    )([labels, y_pred, input_len, label_len])

    model = tf.keras.Model(
        inputs=[base_model.input, labels, label_len],
        outputs=loss,
        name="htr_train_model",
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss=lambda y_true, y_pred: y_pred)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train CNN+LSTM+CTC HTR model")
    parser.add_argument("--csv", required=True, help="Path to dataset CSV")
    parser.add_argument("--output", required=True, help="Output model directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    rows = load_csv(args.csv)
    if not rows:
        raise SystemExit("No training data found. Add corrections and export the dataset first.")

    random.shuffle(rows)
    split = max(1, int(len(rows) * 0.9))
    train_rows = rows[:split]
    val_rows = rows[split:] if len(rows) > 1 else rows[:1]

    vocab = build_vocab(rows)
    save_vocab(vocab, args.output)

    train_ds = build_dataset(train_rows, vocab, args.batch_size, shuffle=True)
    val_ds = build_dataset(val_rows, vocab, args.batch_size, shuffle=False)

    num_classes = len(vocab) + 1
    base_model = build_htr_model(num_classes)
    train_model = build_training_model(base_model)

    train_model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    model_path = os.path.join(args.output, "saved_model")
    base_model.save(model_path)
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()
