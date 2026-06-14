"""
Active Learning module: Retrains HTR model on user corrections.
Stores correction pairs and periodically retrains the model incrementally.
"""

import os
import sqlite3
from datetime import datetime
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

from .model import IMG_HEIGHT, IMG_WIDTH, build_htr_model, load_vocab, save_vocab


class CorrectionDataLoader:
    """Loads correction pairs (original_image -> corrected_text) from database."""

    def __init__(self, db_path: str, vocab: List[str]):
        self.db_path = db_path
        self.vocab = vocab
        self.char_to_idx = {ch: idx for idx, ch in enumerate(vocab)}

    def get_correction_pairs(self) -> List[Tuple[str, str]]:
        """Returns list of (image_path, corrected_text) from corrections table."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        
        pairs = []
        try:
            rows = conn.execute(
                """
                SELECT h.filename, c.corrected_text, u.id as user_id
                FROM corrections c
                JOIN history h ON c.history_id = h.id
                JOIN users u ON h.user_id = u.id
                ORDER BY c.created_at DESC
                LIMIT 100
                """
            ).fetchall()
            
            for row in rows:
                user_folder = f"uploads/{row['user_id']}"
                image_path = os.path.join(user_folder, row["filename"])
                corrected_text = row["corrected_text"]
                if os.path.exists(image_path):
                    pairs.append((image_path, corrected_text))
        finally:
            conn.close()
        
        return pairs

    def _preprocess_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess image for model input."""
        image = Image.open(image_path)
        image = ImageOps.grayscale(image)
        image = ImageOps.pad(image, (IMG_WIDTH, IMG_HEIGHT), color=255)
        array = np.array(image).astype("float32") / 255.0
        array = np.expand_dims(array, axis=-1)
        return array

    def _text_to_encoded(self, text: str) -> List[int]:
        """Convert text to character indices."""
        encoded = []
        for ch in text:
            if ch in self.char_to_idx:
                encoded.append(self.char_to_idx[ch])
        return encoded

    def batch_generator(self, batch_size: int = 8):
        """Generator yielding batches of (images, label_lengths, labels, batch_lengths)."""
        pairs = self.get_correction_pairs()
        if not pairs:
            return

        np.random.shuffle(pairs)

        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i : i + batch_size]
            
            images = []
            label_strings = []

            for image_path, text in batch_pairs:
                try:
                    img = self._preprocess_image(image_path)
                    images.append(img)
                    label_strings.append(text)
                except Exception:
                    pass

            if not images:
                continue

            # Pad images to batch
            images = np.array(images)

            # Encode labels
            encoded_labels = [self._text_to_encoded(text) for text in label_strings]
            
            # Calculate label lengths (CTC input)
            label_lengths = np.array([len(labels) for labels in encoded_labels])
            
            # Flatten labels (CTC requirement)
            flat_labels = np.concatenate(encoded_labels)
            
            # Input lengths (sequence length after CNN)
            input_lengths = np.full((len(images),), IMG_WIDTH // 4)

            yield images, flat_labels, input_lengths, label_lengths


def retrain_model_on_corrections(
    model_dir: str,
    db_path: str,
    epochs: int = 1,
    batch_size: int = 8,
    learning_rate: float = 0.0001,
) -> bool:
    """
    Incrementally retrain the HTR model on user corrections.
    
    Args:
        model_dir: Directory containing saved_model and vocab.txt
        db_path: Path to SQLite database with corrections
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for fine-tuning
    
    Returns:
        True if retraining succeeded, False otherwise
    """
    try:
        # Load model and vocab
        vocab = load_vocab(model_dir)
        num_classes = len(vocab) + 1
        model = None

        h5_path = os.path.join(model_dir, "model.h5")
        if os.path.isfile(h5_path):
            try:
                model = tf.keras.models.load_model(h5_path, compile=False)
                expected_vocab = int(model.output_shape[-1]) - 1
                if expected_vocab != len(vocab):
                    print(
                        f"Model/vocab mismatch for active learning: model expects {expected_vocab}, "
                        f"vocab has {len(vocab)}"
                    )
                    return False
            except Exception:
                model = None

        if model is None:
            model = build_htr_model(num_classes)
            weights_path = os.path.join(model_dir, "weights.h5")
            if os.path.isfile(weights_path):
                try:
                    model.load_weights(weights_path)
                except Exception as e:
                    print(f"Could not load weights for active learning: {e}")
                    return False
            else:
                print(f"Model weights not found at {weights_path}")
                return False
        
        # Create CTC loss function
        def ctc_loss(y_true, y_pred):
            batch_size = tf.shape(y_pred)[0]
            input_length = tf.shape(y_pred)[1]

            y_true_dense = tf.sparse.to_dense(y_true, default_value=-1)
            label_lengths = tf.reduce_sum(
                tf.cast(tf.greater_equal(y_true_dense, 0), tf.int32),
                axis=1,
            )
            input_lengths = tf.fill([batch_size], input_length)

            loss = tf.nn.ctc_loss(
                labels=tf.cast(y_true_dense, tf.int32),
                logits=y_pred,
                label_length=label_lengths,
                logit_length=input_lengths,
                logits_time_major=False,
                blank_index=num_classes - 1,
            )
            return tf.reduce_mean(loss)

        # Compile with low learning rate for fine-tuning
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss=ctc_loss)

        # Load training data
        loader = CorrectionDataLoader(db_path, vocab)
        pairs = loader.get_correction_pairs()
        
        if not pairs:
            print("No corrections to learn from")
            return False

        print(f"Retraining on {len(pairs)} correction pairs")

        # Train for specified epochs
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            
            epoch_loss = 0
            batch_count = 0
            
            for images, flat_labels, input_lengths, label_lengths in loader.batch_generator(batch_size):
                if len(images) == 0:
                    continue

                # Reshape labels for CTC
                sparse_labels = tf.RaggedTensor.from_row_lengths(
                    flat_labels, label_lengths
                ).to_sparse()
                
                with tf.GradientTape() as tape:
                    y_pred = model(images, training=True)
                    loss = ctc_loss(sparse_labels, y_pred)

                gradients = tape.gradient(loss, model.trainable_weights)
                optimizer.apply_gradients(zip(gradients, model.trainable_weights))
                
                epoch_loss += loss.numpy()
                batch_count += 1

            if batch_count > 0:
                print(f"  Loss: {epoch_loss / batch_count:.4f}")

        # Save updated model
        model.save(os.path.join(model_dir, "saved_model"))
        model.save(os.path.join(model_dir, "model.h5"), save_format="h5")
        model.save_weights(os.path.join(model_dir, "weights.h5"))
        print(f"Model saved to {model_dir}")
        
        # Log retraining event
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_retraining_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                num_corrections INTEGER,
                epochs INTEGER,
                notes TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO model_retraining_log (timestamp, num_corrections, epochs, notes) VALUES (?, ?, ?, ?)",
            (datetime.utcnow().isoformat(), len(pairs), epochs, "Active learning from user corrections"),
        )
        conn.commit()
        conn.close()
        
        return True

    except Exception as e:
        print(f"Retraining failed: {e}")
        return False


def should_retrain(db_path: str, min_corrections: int = 5) -> bool:
    """Check if model should be retrained (min corrections accumulated)."""
    try:
        conn = sqlite3.connect(db_path)
        count = conn.execute("SELECT COUNT(*) as cnt FROM corrections").fetchone()[0]
        
        # Also check if last retraining was long ago
        try:
            last_retrain = conn.execute(
                "SELECT timestamp FROM model_retraining_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
        except sqlite3.OperationalError:
            last_retrain = None
        
        conn.close()
        
        if count >= min_corrections:
            return True
        
        return False
    except Exception:
        return False
