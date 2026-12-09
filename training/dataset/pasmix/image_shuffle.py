from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


class ImageShuffle:
	"""Patch-wise shuffle for a mixed PASMix sample.

	The same permutation is applied to image patches and patch labels to keep
	supervision aligned with the shuffled image.
	"""

	def __init__(self, resolution: int, parameter: dict | None = None):
		params = dict(parameter or {})
		self.resolution = int(resolution)
		self.enable = bool(params.get("enable", False))
		self.prob = float(params.get("prob", 1.0))
		self.keep_identity_prob = float(params.get("keep_identity_prob", 0.0))
		if not (0.0 <= self.prob <= 1.0):
			raise ValueError(f"ImageShuffle prob must be in [0, 1], got {self.prob}.")
		if not (0.0 <= self.keep_identity_prob <= 1.0):
			raise ValueError(
				f"ImageShuffle keep_identity_prob must be in [0, 1], got {self.keep_identity_prob}."
			)
		print(
			"[PASMix] Initialized ImageShuffle "
			f"with resolution={self.resolution}, enable={self.enable}, prob={self.prob}"
		)

	def __call__(
		self,
		mixed_image: np.ndarray,
		patch_label: np.ndarray,
		patch_size: int,
	) -> Tuple[np.ndarray, np.ndarray]:
		if not self.enable:
			return mixed_image, patch_label

		if np.random.rand() >= self.prob:
			return mixed_image, patch_label

		return self._shuffle(mixed_image=mixed_image, patch_label=patch_label, patch_size=patch_size)

	def _shuffle(
		self,
		mixed_image: np.ndarray,
		patch_label: np.ndarray,
		patch_size: int,
	) -> Tuple[np.ndarray, np.ndarray]:
		if patch_size <= 0:
			raise ValueError("patch_size must be positive.")

		height, width = mixed_image.shape[:2]
		if height != self.resolution or width != self.resolution:
			raise ValueError(
				f"mixed_image shape ({height}, {width}) does not match resolution({self.resolution})."
			)
		if height % patch_size != 0 or width % patch_size != 0:
			raise ValueError(
				f"mixed_image shape ({height}, {width}) must be divisible by patch_size({patch_size})."
			)

		grid_size = height // patch_size
		if patch_label.shape != (grid_size, grid_size):
			raise ValueError(
				f"patch_label shape {patch_label.shape} does not match expected ({grid_size}, {grid_size})."
			)

		num_cells = grid_size * grid_size
		if num_cells <= 1:
			return mixed_image, patch_label

		if np.random.rand() < self.keep_identity_prob:
			permutation = np.arange(num_cells)
		else:
			permutation = np.random.permutation(num_cells)

		# [H, W, C] -> [N, p, p, C], then apply same permutation for labels.
		image_cells = mixed_image.reshape(grid_size, patch_size, grid_size, patch_size, 3)
		image_cells = image_cells.transpose(0, 2, 1, 3, 4).reshape(num_cells, patch_size, patch_size, 3)
		shuffled_cells = image_cells[permutation]

		shuffled_image = shuffled_cells.reshape(grid_size, grid_size, patch_size, patch_size, 3)
		shuffled_image = shuffled_image.transpose(0, 2, 1, 3, 4).reshape(height, width, 3)

		flat_patch_label = patch_label.reshape(num_cells)
		shuffled_patch_label = flat_patch_label[permutation].reshape(grid_size, grid_size)
		return shuffled_image, shuffled_patch_label


if __name__ == "__main__":
	resolution = 336
	patch_size = 14
	grid_size = resolution // patch_size
	out_dir = Path("./shuffle_samples")
	out_dir.mkdir(parents=True, exist_ok=True)

	# Create a color-coded patch image so shuffled positions are visible.
	mixed_image = np.zeros((resolution, resolution, 3), dtype=np.uint8)
	patch_label = np.zeros((grid_size, grid_size), dtype=np.int64)
	for patch_y in range(grid_size):
		for patch_x in range(grid_size):
			label = (patch_y * grid_size + patch_x) % 4
			patch_label[patch_y, patch_x] = label
			y0, y1 = patch_y * patch_size, (patch_y + 1) * patch_size
			x0, x1 = patch_x * patch_size, (patch_x + 1) * patch_size
			if label == 0:
				mixed_image[y0:y1, x0:x1] = (255, 64, 64)
			elif label == 1:
				mixed_image[y0:y1, x0:x1] = (64, 255, 64)
			elif label == 2:
				mixed_image[y0:y1, x0:x1] = (64, 64, 255)
			else:
				mixed_image[y0:y1, x0:x1] = (240, 220, 80)

	shuffle = ImageShuffle(
		resolution=resolution,
		parameter={
			"enable": True,
			"prob": 1.0,
			"keep_identity_prob": 0.0,
		},
	)

	shuffled_image, shuffled_patch_label = shuffle(
		mixed_image=mixed_image,
		patch_label=patch_label,
		patch_size=patch_size,
	)

	# Save visual previews.
	label_vis_before = (patch_label.astype(np.float32) / float(max(1, int(patch_label.max()))) * 255.0).astype(np.uint8)
	label_vis_after = (
		shuffled_patch_label.astype(np.float32) / float(max(1, int(shuffled_patch_label.max()))) * 255.0
	).astype(np.uint8)

	cv2.imwrite(str(out_dir / "mixed_before.png"), cv2.cvtColor(mixed_image, cv2.COLOR_RGB2BGR))
	cv2.imwrite(str(out_dir / "mixed_after.png"), cv2.cvtColor(shuffled_image, cv2.COLOR_RGB2BGR))
	cv2.imwrite(str(out_dir / "patch_label_before.png"), label_vis_before)
	cv2.imwrite(str(out_dir / "patch_label_after.png"), label_vis_after)

	# Quick consistency checks.
	before_counts = np.bincount(patch_label.reshape(-1), minlength=4)
	after_counts = np.bincount(shuffled_patch_label.reshape(-1), minlength=4)
	is_hist_equal = np.array_equal(before_counts, after_counts)
	is_shape_ok = shuffled_image.shape == mixed_image.shape

	print(f"Saved shuffle test artifacts to {out_dir.resolve()}")
	print(f"image_shape_before={mixed_image.shape}, image_shape_after={shuffled_image.shape}")
	print(f"label_hist_before={before_counts.tolist()}")
	print(f"label_hist_after={after_counts.tolist()}")
	print(f"histogram_preserved={is_hist_equal}, shape_preserved={is_shape_ok}")
