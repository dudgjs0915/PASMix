
from __future__ import annotations

import random
from typing import Callable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .image_perturbation import ImagePerturbation


class SourceSelector:
	def __init__(
		self,
		image_paths: Sequence[str],
		labels: Sequence[int],
		load_image_fn: Callable[[str], Image.Image],
		resolution: int = 224,
		image_perturbation_parameter: dict | None = None,
		source_selector_parameter: dict | None = None,
	):
		self.image_paths = list(image_paths)
		self.labels = [int(label) for label in labels]
		self.load_image_fn = load_image_fn
		self.resolution = int(resolution)
		perturbation_params = dict(image_perturbation_parameter or {})
		selector_params = dict(source_selector_parameter or {})

		pair_mode = selector_params.get("pair_mode", selector_params.get("mode", "random"))
		self.pair_mode = str(pair_mode).strip().lower().replace("_", "-")
		valid_pair_modes = {"random", "real-real", "real-ai", "ai-ai", "real-ai-and-real-real"}
		if self.pair_mode not in valid_pair_modes:
			raise ValueError(
				f"Invalid source selector mode: {self.pair_mode}. "
				f"Expected one of {sorted(valid_pair_modes)}"
			)

		self._real_indices = [idx for idx, label in enumerate(self.labels) if int(label) == 0]
		self._ai_indices = [idx for idx, label in enumerate(self.labels) if int(label) != 0]
		self.image_perturbation = ImagePerturbation(parameter=perturbation_params)
		print(
			f"[PASMix] Initialized SourceSelector with {len(self.image_paths)} images, "
			f"resolution={self.resolution}, pair_mode={self.pair_mode}, "
			f"perturbation_params={perturbation_params}"
		)

	def __call__(self, num_regions: int) -> tuple[List[np.ndarray], List[str], List[int]]:
		if self.pair_mode == "random":
			return self._sample_valid_sources(num_regions)
		return self._sample_valid_sources_with_pair_mode(num_regions)

	def _sample_valid_sources(self, num_regions: int) -> tuple[List[np.ndarray], List[str], List[int]]:
		candidate_indices = random.sample(range(len(self.image_paths)), len(self.image_paths))
		selected_images: List[np.ndarray] = []
		selected_paths: List[str] = []
		selected_labels: List[int] = []

		for index in candidate_indices:
			image_path = self.image_paths[index]
			try:
				image_array = self._load_and_perturb(image_path)
			except Exception:
				# Skip unreadable/corrupted image files and keep searching.
				continue

			selected_images.append(image_array)
			selected_paths.append(image_path)
			selected_labels.append(int(self.labels[index]))

			if len(selected_images) == num_regions:
				break

		if len(selected_images) < num_regions:
			raise ValueError(
				f"PASMix failed to sample {num_regions} valid images; "
				f"only {len(selected_images)} could be loaded."
			)

		return selected_images, selected_paths, selected_labels

	def _sample_valid_sources_with_pair_mode(self, num_regions: int) -> tuple[List[np.ndarray], List[str], List[int]]:
		if num_regions < 2:
			raise ValueError("pair_mode selection requires num_regions >= 2")

		pair_requirements = {
			"real-real": [0, 0],
			"real-ai": [0, 1],
			"ai-ai": [1, 1],
		}
		if self.pair_mode == "real-ai-and-real-real":
			required_labels = random.choice(([0, 0], [0, 1]))
		else:
			required_labels = pair_requirements[self.pair_mode]

		real_count = len(self._real_indices)
		ai_count = len(self._ai_indices)
		if required_labels.count(0) > real_count or required_labels.count(1) > ai_count:
			raise ValueError(
				f"PASMix source_selector pair_mode='{self.pair_mode}' cannot be satisfied "
				f"with current pool (real={real_count}, ai={ai_count})."
			)

		selected_images: List[np.ndarray] = []
		selected_paths: List[str] = []
		selected_labels: List[int] = []
		used_indices: set[int] = set()

		for label in required_labels:
			candidate_pool = self._real_indices if label == 0 else self._ai_indices
			candidate_indices = random.sample(candidate_pool, len(candidate_pool))
			loaded = False
			for index in candidate_indices:
				if index in used_indices:
					continue
				image_path = self.image_paths[index]
				try:
					image_array = self._load_and_perturb(image_path)
				except Exception:
					continue

				selected_images.append(image_array)
				selected_paths.append(image_path)
				selected_labels.append(int(self.labels[index]))
				used_indices.add(index)
				loaded = True
				break

			if not loaded:
				target_name = "real" if label == 0 else "ai"
				raise ValueError(
					f"PASMix failed to load a valid '{target_name}' source for pair_mode='{self.pair_mode}'."
				)

		remaining_indices = [idx for idx in range(len(self.image_paths)) if idx not in used_indices]
		random.shuffle(remaining_indices)

		for index in remaining_indices:
			if len(selected_images) == num_regions:
				break

			image_path = self.image_paths[index]
			try:
				image_array = self._load_and_perturb(image_path)
			except Exception:
				continue

			selected_images.append(image_array)
			selected_paths.append(image_path)
			selected_labels.append(int(self.labels[index]))

		if len(selected_images) < num_regions:
			raise ValueError(
				f"PASMix failed to sample {num_regions} valid images for pair_mode='{self.pair_mode}'; "
				f"only {len(selected_images)} could be loaded."
			)

		return selected_images, selected_paths, selected_labels

	def _load_and_perturb(self, image_path: str) -> np.ndarray:
		image = self.load_image_fn(image_path)
		if isinstance(image, Image.Image):
			image_array = np.array(image, dtype=np.uint8)
		else:
			image_array = np.array(image, dtype=np.uint8)

		if image_array.ndim == 2:
			image_array = np.stack([image_array] * 3, axis=-1)
		elif image_array.ndim == 3 and image_array.shape[2] == 4:
			image_array = image_array[:, :, :3]

		if image_array.shape[0] != self.resolution or image_array.shape[1] != self.resolution:
			image_array = cv2.resize(image_array, (self.resolution, self.resolution), interpolation=cv2.INTER_CUBIC)

		return self.image_perturbation(image_array)