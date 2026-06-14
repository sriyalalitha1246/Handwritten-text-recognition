"""
Synthetic Handwritten Text Dataset Generator.
Creates training pairs: (image, text) for CNN+LSTM+CTC training.
"""

import os
import random
from typing import Iterable, List, Tuple
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

from .model import IMG_HEIGHT, IMG_WIDTH


class AugmentationPipeline:
    """Apply random augmentations to training images for better generalization."""

    def __init__(self):
        pass

    def augment(self, image: Image.Image) -> Image.Image:
        """Apply aggressive random transformations to simulate handwriting variations."""
        # 1. Random Rotation (wider range for natural handwriting variation)
        if random.random() > 0.3:
            angle = random.uniform(-8, 8)
            image = image.rotate(angle, resample=Image.BILINEAR, fillcolor=255, expand=False)

        # 2. Random Scaling/Zoom with padding preservation
        if random.random() > 0.4:
            scale = random.uniform(0.85, 1.15)
            w, h = image.size
            new_w, new_h = int(w * scale), int(h * scale)
            image = image.resize((new_w, new_h), resample=Image.BICUBIC)
            # Pad or crop back to original size
            if new_w < w or new_h < h:
                # Pad with white
                padded = Image.new('L', (w, h), color=255)
                offset_x = (w - new_w) // 2
                offset_y = (h - new_h) // 2
                padded.paste(image, (max(0, offset_x), max(0, offset_y)))
                image = padded
            else:
                # Crop
                left = (new_w - w) // 2
                top = (new_h - h) // 2
                image = image.crop((left, top, left + w, top + h))

        # 3. Random Shear/Perspective distortion (simulates viewing angle)
        if random.random() > 0.5:
            img_array = np.array(image).astype(np.float32)
            # Apply horizontal shear
            shear_amount = random.uniform(-0.15, 0.15)
            h, w = img_array.shape
            for y in range(h):
                offset = int(shear_amount * w * (y / h))
                if offset != 0:
                    img_array[y] = np.roll(img_array[y], offset)
            image = Image.fromarray(np.uint8(np.clip(img_array, 0, 255)))

        # 4. Aggressive Blur (various kernel sizes)
        if random.random() > 0.5:
            radius = random.uniform(0.2, 1.2)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        # 5. Aggressive Noise (higher std dev)
        if random.random() > 0.4:
            img_array = np.array(image).astype(np.float32)
            std_dev = random.uniform(5, 25)
            noise = np.random.normal(0, std_dev, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255)
            image = Image.fromarray(np.uint8(img_array))

        # 6. Random contrast adjustment (simulates ink intensity variation)
        if random.random() > 0.5:
            img_array = np.array(image).astype(np.float32) / 255.0
            contrast = random.uniform(0.7, 1.3)
            mean = np.mean(img_array)
            img_array = mean + (img_array - mean) * contrast
            img_array = np.clip(img_array * 255, 0, 255)
            image = Image.fromarray(np.uint8(img_array))

        return image


class SyntheticDataloader:
    """Generate synthetic handwritten-like text images for training."""

    def __init__(self, vocab: List[str], num_samples: int = 500):
        self.vocab = vocab
        self.num_samples = num_samples
        self.char_to_idx = {ch: idx for idx, ch in enumerate(vocab)}
        
        # Try to use a monospace font; fallback to default
        self.font_size = 40
        try:
            # Windows system fonts
            self.font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", self.font_size)
        except:
            try:
                # Fallback
                self.font = ImageFont.truetype("arial.ttf", self.font_size)
            except:
                # Last resort
                self.font = ImageFont.load_default()

    def _draw_handwritten_text(self, text: str) -> Image.Image:
        """Generate a synthetic handwritten-like image of text."""
        # Create image
        img = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), color=255)
        draw = ImageDraw.Draw(img)
        
        # Add slight rotation and distortion to simulate handwriting
        angle = random.uniform(-3, 3)
        
        # Calculate position to center text
        bbox = draw.textbbox((0, 0), text, font=self.font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = max(5, (IMG_WIDTH - text_width) // 2)
        y = max(5, (IMG_HEIGHT - text_height) // 2)
        
        # Draw text with slight variations
        color = random.randint(0, 50)  # Dark gray to black
        draw.text((x, y), text, fill=color, font=self.font)
        
        # Add noise and blur for realistic effect
        if random.random() > 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Add slight noise
        if random.random() > 0.4:
            img_array = np.array(img, dtype=np.float32)
            noise = np.random.normal(0, 5, img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255)
            img = Image.fromarray(np.uint8(img_array))
        
        # Rotate if random
        if random.random() > 0.6:
            img = img.rotate(angle, expand=False, fillcolor=255)
        
        return img

    def _text_to_encoded(self, text: str) -> List[int]:
        """Convert text to character indices."""
        encoded = []
        for ch in text:
            if ch in self.char_to_idx:
                encoded.append(self.char_to_idx[ch])
        return encoded

    def generate_batch(self, batch_size: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate a batch of training data.
        Returns: (images, flat_labels, input_lengths, label_lengths)
        """
        texts = []
        images = []
        
        for _ in range(batch_size):
            # Generate random text
            text_len = random.randint(3, 15)
            text = "".join(random.choices(self.vocab, k=text_len))
            
            # Generate synthetic image
            img = self._draw_handwritten_text(text)
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=-1)
            
            images.append(img_array)
            texts.append(text)
        
        # Stack images
        images = np.array(images)
        
        # Encode labels
        encoded_labels = [self._text_to_encoded(text) for text in texts]
        
        # Calculate label lengths (CTC input)
        label_lengths = np.array([len(labels) for labels in encoded_labels])
        
        # Flatten labels (CTC requirement)
        flat_labels = np.concatenate(encoded_labels)
        
        # Input lengths (sequence length after CNN downsampling)
        input_lengths = np.full((len(images),), IMG_WIDTH // 4)
        
        return images, flat_labels, input_lengths, label_lengths

    def batch_generator(self, batch_size: int = 8, epochs: int = 5):
        """Generator that yields batches indefinitely."""
        epoch = 0
        while epoch < epochs:
            yield self.generate_batch(batch_size)
            epoch += 1


def get_default_vocab() -> List[str]:
    """Return default vocabulary: lowercase, uppercase, digits, punctuation."""
    vocab = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?'-:")
    return vocab


def build_vocab_from_texts(texts: Iterable[str]) -> List[str]:
    """Build a sorted vocab list from dataset texts."""
    charset = set()
    for text in texts:
        if not text:
            continue
        charset.update(text)
    vocab = sorted(charset)
    return vocab


def _bytes_to_image_array(image_bytes: bytes) -> np.ndarray:
    """Convert image bytes to normalized grayscale array."""
    image = Image.open(io.BytesIO(image_bytes))
    image = ImageOps.grayscale(image)
    image = ImageOps.pad(image, (IMG_WIDTH, IMG_HEIGHT), color=255)
    array = np.array(image).astype("float32") / 255.0
    array = np.expand_dims(array, axis=-1)
    return array


class IamKaggleDataloader:
    """Load IAM Kaggle parquet dataset and yield batches for training."""

    def __init__(self, df, vocab: List[str], shuffle: bool = True, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.shuffle = shuffle
        self.augment = augment
        self.augmentor = AugmentationPipeline() if augment else None
        self.char_to_idx = {ch: idx for idx, ch in enumerate(vocab)}

    def _text_to_encoded(self, text: str) -> List[int]:
        encoded = []
        for ch in text:
            if ch in self.char_to_idx:
                encoded.append(self.char_to_idx[ch])
        return encoded

    def batch_generator(self, batch_size: int = 8, epochs: int = 1):
        indices = list(range(len(self.df)))
        for _ in range(epochs):
            if self.shuffle:
                random.shuffle(indices)

            batch_images = []
            batch_labels = []

            for idx in indices:
                row = self.df.iloc[idx]
                text = str(row.get("text", "")).strip()
                image_obj = row.get("image", {})
                image_bytes = None

                # Support both schemas:
                # 1) nested dict column: image = {"bytes": ...}
                # 2) flattened parquet columns: image.bytes, image.path
                if isinstance(image_obj, dict) and "bytes" in image_obj:
                    image_bytes = image_obj.get("bytes")
                else:
                    image_bytes = row.get("image.bytes")

                if not text or not image_bytes:
                    continue

                try:
                    image = Image.open(io.BytesIO(image_bytes))
                    image = ImageOps.grayscale(image)

                    # Apply augmentation if enabled
                    if self.augment and self.augmentor:
                        image = self.augmentor.augment(image)

                    image = ImageOps.pad(image, (IMG_WIDTH, IMG_HEIGHT), color=255)
                    array = np.array(image).astype("float32") / 255.0
                    image_array = np.expand_dims(array, axis=-1)
                except Exception:
                    continue

                encoded = self._text_to_encoded(text)
                if not encoded:
                    continue

                batch_images.append(image_array)
                batch_labels.append(encoded)

                if len(batch_images) == batch_size:
                    images = np.array(batch_images)
                    label_lengths = np.array([len(labels) for labels in batch_labels])
                    flat_labels = np.concatenate(batch_labels)
                    input_lengths = np.full((len(images),), IMG_WIDTH // 4)

                    yield images, flat_labels, input_lengths, label_lengths

                    batch_images = []
                    batch_labels = []

            if batch_images:
                images = np.array(batch_images)
                label_lengths = np.array([len(labels) for labels in batch_labels])
                flat_labels = np.concatenate(batch_labels)
                input_lengths = np.full((len(images),), IMG_WIDTH // 4)

                yield images, flat_labels, input_lengths, label_lengths
