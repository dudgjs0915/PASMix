from __future__ import annotations

import random
from typing import Sequence

import cv2
import numpy as np


class ImagePerturbation:
    def __init__(self, parameter: dict | None = None):
        params = dict(parameter or {})
        self.enable = bool(params.get("enable", True))
        self.mode = str(params.get("mode", "random")).lower()
        self.prob = float(params.get("prob", params.get("mix_prob", 0.5)))
        self.jpeg_prob = float(params.get("jpeg_prob", 0.5))
        self.blur_prob = float(params.get("blur_prob", 0.3))
        self.noise_prob = float(params.get("noise_prob", 0.3))
        self.brightness_prob = float(params.get("brightness_prob", 0.3))
        self.jpeg_quality_low = int(params.get("jpeg_quality_low", 60))
        self.jpeg_quality_high = int(params.get("jpeg_quality_high", 95))
        self.blur_kernel_choices = tuple(int(k) for k in params.get("blur_kernel_choices", (3, 5)))
        self.noise_std_low = float(params.get("noise_std_low", 2.0))
        self.noise_std_high = float(params.get("noise_std_high", 10.0))
        self.brightness_low = float(params.get("brightness_low", 0.85))
        self.brightness_high = float(params.get("brightness_high", 1.15))
        self.contrast_low = float(params.get("contrast_low", 0.85))
        self.contrast_high = float(params.get("contrast_high", 1.15))

        if self.mode not in ("random", "either", "both"):
            raise ValueError(
                f"mode must be one of ('random', 'either', 'both'), got '{self.mode}'."
            )

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if not self.enable:
            return image

        if self.mode == "random":
            return self._apply_random_perturbations(image)
        if self.mode == "either":
            return self._apply_either_perturbation(image)
        if self.mode == "both":
            return self._apply_both_perturbations(image)
        return image

    def _apply_random_perturbations(self, image: np.ndarray) -> np.ndarray:
        output = image.copy()

        if self.jpeg_prob > 0 and random.random() < self.jpeg_prob:
            output = self._apply_jpeg(output)

        if self.blur_prob > 0 and random.random() < self.blur_prob:
            output = self._apply_blur(output)

        if self.noise_prob > 0 and random.random() < self.noise_prob:
            output = self._apply_noise(output)

        if self.brightness_prob > 0 and random.random() < self.brightness_prob:
            output = self._apply_brightness_contrast(output)

        return output

    def _apply_either_perturbation(self, image: np.ndarray) -> np.ndarray:
        perturbations = []

        if self.jpeg_prob > 0:
            perturbations.append("jpeg")
        if self.blur_prob > 0:
            perturbations.append("blur")
        if self.noise_prob > 0:
            perturbations.append("noise")
        if self.brightness_prob > 0:
            perturbations.append("brightness")

        if not perturbations:
            return image.copy()

        output = image.copy()
        selected_perturbation = random.choice(perturbations)

        if selected_perturbation == "jpeg":
            output = self._apply_jpeg(output)
        elif selected_perturbation == "blur":
            output = self._apply_blur(output)
        elif selected_perturbation == "noise":
            output = self._apply_noise(output)
        elif selected_perturbation == "brightness":
            output = self._apply_brightness_contrast(output)

        return output

    def _apply_both_perturbations(self, image: np.ndarray) -> np.ndarray:
        output = image.copy()

        if self.jpeg_prob > 0:
            output = self._apply_jpeg(output)
        if self.blur_prob > 0:
            output = self._apply_blur(output)
        if self.noise_prob > 0:
            output = self._apply_noise(output)
        if self.brightness_prob > 0:
            output = self._apply_brightness_contrast(output)

        return output

    def _apply_jpeg(self, image: np.ndarray) -> np.ndarray:
        quality = random.randint(self.jpeg_quality_low, self.jpeg_quality_high)
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        success, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), encode_params)
        if not success:
            return image
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            return image
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    def _apply_blur(self, image: np.ndarray) -> np.ndarray:
        kernel = random.choice(self.blur_kernel_choices) if self.blur_kernel_choices else 3
        if kernel % 2 == 0:
            kernel += 1
        return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=0)

    def _apply_noise(self, image: np.ndarray) -> np.ndarray:
        noise_std = random.uniform(self.noise_std_low, self.noise_std_high)
        noise = np.random.normal(0.0, noise_std, size=image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    def _apply_brightness_contrast(self, image: np.ndarray) -> np.ndarray:
        brightness = random.uniform(self.brightness_low, self.brightness_high)
        contrast = random.uniform(self.contrast_low, self.contrast_high)
        return np.clip((image.astype(np.float32) * contrast) + (brightness - 1.0) * 32.0, 0, 255).astype(np.uint8)