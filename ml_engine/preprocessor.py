"""
ScriptIQ - Phase 2: Smart Image Preprocessing & Augmentation Pipeline
Location: D:\CodeAlpha\ScriptIQ\ml_engine\preprocessor.py

Implements Feature #5 (Smart Image Preprocessing):
1. Image validation & Grayscale conversion
2. Smart polarity detection (auto-inverts dark-ink-on-light-paper to white-on-black)
3. Gaussian noise reduction & Otsu/Adaptive thresholding
4. Tight bounding-box extraction & aspect-ratio preserving resize (20x20 inner box)
5. Center-of-Mass (Image Moments) alignment inside a 28x28 frame
6. Normalization to float32 [0.0, 1.0] & tensor reshaping (28, 28, 1)
7. Stratified Train / Validation / Test dataset splitting & Data Augmentation
"""

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf


class SmartPreprocessor:
    """
    Reusable Computer Vision preprocessing pipeline for single characters (Digits & Alphabets)
    and sequence inputs, ensuring zero training-serving skew between training and FastAPI inference.
    """

    def __init__(self, target_size=(28, 28), inner_box_size=20):
        self.target_size = target_size
        self.inner_box_size = inner_box_size

    @staticmethod
    def validate_and_to_grayscale(image: np.ndarray) -> np.ndarray:
        """
        Step 1: Validates input array and converts RGB/RGBA images to 2D uint8 Grayscale.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Invalid or empty image provided to preprocessor.")

        # Handle float images in [0, 1] by scaling back to [0, 255] uint8 for OpenCV ops
        if image.dtype in [np.float32, np.float64] and image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

        # Convert 3-channel (RGB/BGR) or 4-channel (RGBA from HTML5 Canvas) to Grayscale
        if image.ndim == 3:
            if image.shape[2] == 4:
                # For transparent RGBA canvas drawings, blend onto black or white appropriately
                alpha = image[:, :, 3] / 255.0
                rgb_gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
                # If RGB strokes are dark on transparent background, use alpha channel directly
                if np.mean(rgb_gray[alpha > 0.1]) < 127 if np.any(alpha > 0.1) else False:
                    gray = (alpha * 255).astype(np.uint8)
                else:
                    gray = (rgb_gray * alpha).astype(np.uint8)
                return gray
            elif image.shape[2] == 3:
                return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            elif image.shape[2] == 1:
                return image[:, :, 0]
        return image

    @staticmethod
    def denoise_and_threshold(gray: np.ndarray, apply_blur: bool = True) -> np.ndarray:
        """
        Step 2 & 3: Noise reduction, automatic background polarity detection, and thresholding.
        Ensures output is ALWAYS White Ink (high pixel values) on Pure Black Background (0).
        """
        # Slight Gaussian blur to smooth jagged digital edges or paper grain
        if apply_blur and min(gray.shape[:2]) >= 28:
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        else:
            blurred = gray.copy()

        # Check border pixels & median to determine if background is Light (paper) or Dark (canvas/MNIST)
        h, w = blurred.shape
        border_pixels = np.concatenate([
            blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]
        ])
        is_light_background = np.median(border_pixels) > 127 or np.median(blurred) > 127

        if is_light_background:
            # Invert and apply Otsu thresholding to separate dark ink from light paper/shadows
            _, thresh = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            # Keep grayscale stroke anti-aliasing inside the detected ink mask
            inverted = 255 - blurred
            cleaned = cv2.bitwise_and(inverted, inverted, mask=thresh)
        else:
            # Already dark background: suppress low-intensity background noise (< 30)
            _, mask = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)
            cleaned = cv2.bitwise_and(blurred, blurred, mask=mask)

        # Morphological removal of isolated 1-pixel noise specks if image is high-res
        if min(h, w) > 50:
            kernel = np.ones((2, 2), np.uint8)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

        return cleaned

    def crop_and_center_character(self, binary_img: np.ndarray) -> np.ndarray:
        """
        Step 4 & 5:
        - Finds the tight bounding box around non-zero ink pixels.
        - Resizes longest dimension to `inner_box_size` (20px) preserving aspect ratio.
        - Pads to `target_size` (28x28) and shifts via Center of Mass (Image Moments) to (14, 14).
        """
        coords = cv2.findNonZero(binary_img)
        if coords is None:
            # Blank image fallback
            return np.zeros(self.target_size, dtype=np.uint8)

        x, y, w, h = cv2.boundingRect(coords)
        cropped = binary_img[y : y + h, x : x + w]

        # Aspect-ratio preserving resize so longest side = 20 pixels
        max_dim = max(w, h)
        scale = self.inner_box_size / float(max_dim)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

        # Place inside a 28x28 black canvas (initially geometrically centered)
        target_h, target_w = self.target_size
        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        pad_y = (target_h - new_h) // 2
        pad_x = (target_w - new_w) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        # Compute Center of Mass using Image Moments and shift to exact center (14, 14)
        moments = cv2.moments(canvas)
        if moments["m00"] > 0:
            cm_x = moments["m10"] / moments["m00"]
            cm_y = moments["m01"] / moments["m00"]
            shift_x = int(round(target_w / 2.0 - cm_x))
            shift_y = int(round(target_h / 2.0 - cm_y))

            # Limit shift so we never clip ink off the 28x28 edge
            shift_x = np.clip(shift_x, -4, 4)
            shift_y = np.clip(shift_y, -4, 4)

            translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(canvas, translation_matrix, (target_w, target_h))

        return canvas

    def preprocess_single_image(self, image: np.ndarray, return_steps: bool = False):
        """
        Complete end-to-end preprocessing for a single uploaded or canvas-drawn character image.
        Returns normalized tensor of shape (28, 28, 1) in float32 [0.0, 1.0].
        If `return_steps=True`, also returns intermediate images for visual inspection/UI display.
        """
        gray = self.validate_and_to_grayscale(image)
        denoised = self.denoise_and_threshold(gray)
        centered = self.crop_and_center_character(denoised)

        # Step 6: Normalize to [0.0, 1.0] float32 and expand channel dimension -> (28, 28, 1)
        normalized = centered.astype(np.float32) / 255.0
        tensor = np.expand_dims(normalized, axis=-1)

        if return_steps:
            steps = {
                "1_original_gray": gray,
                "2_denoised_thresholded": denoised,
                "3_cropped_centered_28x28": centered,
                "4_normalized_tensor": tensor,
            }
            return tensor, steps
        return tensor

    @staticmethod
    def prepare_dataset_splits(
        x_train_raw: np.ndarray,
        y_train_raw: np.ndarray,
        x_test_raw: np.ndarray,
        y_test_raw: np.ndarray,
        val_ratio: float = 0.10,
        random_state: int = 42,
    ):
        """
        Step 7: Normalizes batch dataset arrays to float32 [0.0, 1.0], adds channel dim (N, 28, 28, 1),
        and performs a stratified split to create Train, Validation, and Test sets.
        """
        # Normalize [0, 255] -> [0.0, 1.0] float32 and reshape to (N, 28, 28, 1)
        x_train_full = np.expand_dims(x_train_raw.astype(np.float32) / 255.0, axis=-1)
        x_test = np.expand_dims(x_test_raw.astype(np.float32) / 255.0, axis=-1)

        # Stratified split ensures every class (0-9 or A-Z) has exact equal representation in Val set
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_full,
            y_train_raw,
            test_size=val_ratio,
            stratify=y_train_raw,
            random_state=random_state,
        )

        return (x_train, y_train), (x_val, y_val), (x_test, y_test_raw)


def build_augmentation_layer():
    """
    Returns a GPU-accelerated Keras preprocessing pipeline for real-time data augmentation
    during CNN training (slight rotations, zooms, and translations).
    """
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(factor=0.08, fill_mode="constant", fill_value=0.0),
            tf.keras.layers.RandomZoom(height_factor=(-0.08, 0.08), width_factor=(-0.08, 0.08), fill_mode="constant", fill_value=0.0),
            tf.keras.layers.RandomTranslation(height_factor=0.08, width_factor=0.08, fill_mode="constant", fill_value=0.0),
        ],
        name="data_augmentation_pipeline",
    )