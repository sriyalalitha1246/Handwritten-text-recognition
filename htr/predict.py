import os
from typing import List

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import tensorflow as tf

from .model import IMG_HEIGHT, IMG_WIDTH, build_htr_model, load_vocab


def _build_decoder(vocab: List[str]):
    index_to_char = {index: ch for index, ch in enumerate(vocab)}

    def decode(indices: np.ndarray) -> str:
        chars = []
        for index in indices:
            if index < 0 or index >= len(vocab):
                continue
            chars.append(index_to_char[index])
        return "".join(chars)

    return decode


def _preprocess_pil(image: Image.Image) -> np.ndarray:
    image = ImageOps.grayscale(image)
    image = ImageOps.pad(image, (IMG_WIDTH, IMG_HEIGHT), color=255)
    array = np.array(image).astype("float32") / 255.0
    array = np.expand_dims(array, axis=-1)
    return np.expand_dims(array, axis=0)


def _preprocess_variants(image: Image.Image) -> List[np.ndarray]:
    """Generate multiple normalized variants and let decoding score pick the best."""
    gray = ImageOps.grayscale(image)
    gray = ImageOps.autocontrast(gray)
    smooth = gray.filter(ImageFilter.MedianFilter(size=3))
    sharp = smooth.filter(ImageFilter.UnsharpMask(radius=2, percent=180, threshold=3))
    inverted = ImageOps.invert(sharp)

    variants = [gray, smooth, sharp, inverted]
    return [_preprocess_pil(variant) for variant in variants]


class HTRPredictor:
    def __init__(self, model_dir: str, temperature: float = 1.5, beam_width: int = 10) -> None:
        self.model_dir = model_dir
        self.temperature = max(float(temperature), 1.0)
        self.beam_width = max(int(beam_width), 1)
        self.model = self._load_model()
        self.vocab = self._load_compatible_vocab()
        self.decode = _build_decoder(self.vocab)

    def _load_compatible_vocab(self) -> List[str]:
        vocab = load_vocab(self.model_dir)
        model_classes = int(self.model.output_shape[-1])
        expected_vocab = model_classes - 1
        if len(vocab) != expected_vocab:
            if len(vocab) > expected_vocab:
                print(
                    f"Warning: vocabulary/model mismatch (vocab={len(vocab)}, model={expected_vocab}). "
                    f"Truncating vocabulary to {expected_vocab} characters for compatibility."
                )
                vocab = vocab[:expected_vocab]
            else:
                print(
                    f"Warning: vocabulary/model mismatch (vocab={len(vocab)}, model={expected_vocab}). "
                    "Padding vocabulary with placeholder symbols for compatibility."
                )
                for i in range(expected_vocab - len(vocab)):
                    vocab.append(f"¤{i}")
        return vocab

    def _load_model(self) -> tf.keras.Model:
        """Load model preferring serialized inference artifacts, then raw weights."""
        weights_path = os.path.join(self.model_dir, "weights.h5")

        # First try loading full serialized model files.
        h5_path = os.path.join(self.model_dir, "model.h5")
        if os.path.isfile(h5_path):
            try:
                print(f"[HTR] Loading model from {h5_path}")
                return tf.keras.models.load_model(h5_path, compile=False)
            except Exception as e:
                print(f"Warning: Could not load model from {h5_path}: {e}")

        saved_model_path = os.path.join(self.model_dir, "saved_model")
        if os.path.isdir(saved_model_path):
            try:
                print(f"[HTR] Loading model from {saved_model_path}")
                return tf.keras.models.load_model(saved_model_path, compile=False)
            except Exception as e:
                print(f"Warning: Could not load SavedModel from {saved_model_path}: {e}")

        # Last fallback: rebuild model from code and load raw weights.
        vocab = load_vocab(self.model_dir)
        num_classes = len(vocab) + 1
        model = build_htr_model(num_classes)

        if os.path.isfile(weights_path):
            try:
                print(f"[HTR] Loading weights from {weights_path}")
                model.load_weights(weights_path)
                return model
            except Exception as e:
                print(f"Warning: Could not load weights from {weights_path}: {e}")
        
        raise FileNotFoundError(
            f"HTR model not found. Looked for weights at {weights_path}, "
            f"model at {h5_path}, and SavedModel at {saved_model_path}. "
            f"Please train the model first using train_model.py"
        )

    def predict(self, image: Image.Image) -> str:
        text, _ = self.predict_with_score(image)
        return text

    def predict_with_score(self, image: Image.Image) -> tuple[str, float]:
        best_text = ""
        best_score = -1.0

        for batch in _preprocess_variants(image):
            logits = self.model.predict(batch, verbose=0)
            y_pred = tf.nn.softmax(logits / self.temperature, axis=-1).numpy()
            input_len = np.full((y_pred.shape[0],), y_pred.shape[1])

            max_probs = np.max(y_pred[0], axis=-1)
            confidence = float(np.mean(max_probs))

            decode_candidates = []
            greedy_decoded, _ = tf.keras.backend.ctc_decode(y_pred, input_length=input_len, greedy=True)
            decode_candidates.append((greedy_decoded, 0.0))
            beam_decoded, _ = tf.keras.backend.ctc_decode(
                y_pred,
                input_length=input_len,
                greedy=False,
                beam_width=self.beam_width,
                top_paths=1,
            )
            decode_candidates.append((beam_decoded, 0.02))

            for decoded_tensor, bias in decode_candidates:
                indices = decoded_tensor[0].numpy()
                if indices.size == 0:
                    continue

                text = self.decode(indices[0]).strip()
                if not text:
                    continue

                alnum = sum(ch.isalnum() for ch in text)
                words = len(text.split())
                text_quality = float(alnum + (words * 2))
                score = (confidence * 100.0) + text_quality + bias

                if score > best_score:
                    best_score = score
                    best_text = text

        if best_score < 0:
            return "", 0.0
        return best_text, best_score
