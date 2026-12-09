"""Modular PASMix augmentation entrypoint.

This module replaces the legacy monolithic PASMix implementation by
orchestrating the helpers in `training/dataset/pasmix/`:

- patch_selector.py
- mask_generator.py
- image_blender.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .pasmix.patch_selector import PatchSelector
from .pasmix.mask_generator import MaskGenerator
from .pasmix.image_blender import ImageBlender
from .pasmix.image_shuffle import ImageShuffle
from .pasmix.source_selector import SourceSelector


@dataclass(frozen=True)
class PASMixSample:
	image: np.ndarray
	label: int
	fake_ratio_label: float
	# Source slot id per patch (0, 1, 2, 3).
	patch_label: np.ndarray
	# 0=real-origin, 1=fake-origin per patch.
	patch_domain_label: np.ndarray
	# Source slot -> domain mapping (len=4, -1 for unused).
	source_domain_label: np.ndarray
	selected_paths: Sequence[str]
	selected_labels: Sequence[int]


class PASMixAugmentation:
	"""Patch-aware training-time sample mixer."""

	def __init__(
		self,
		image_paths: Sequence[str],
		labels: Sequence[int],
		load_image_fn,
		resolution: int = 224,
		pasmix_parameter: dict | None = None,
		image_perturbation_parameter: dict | None = None,
		mask_generator_parameter: dict | None = None,
		image_shuffle_parameter: dict | None = None,
	):
		params = dict(pasmix_parameter or {})
		perturbation_params = dict(image_perturbation_parameter or {})
		mask_params = dict(mask_generator_parameter or {})
		shuffle_params = dict(image_shuffle_parameter or {})
		source_selector_params = dict(params.get("source_selector_parameter", {}))
		if "source_selector_mode" in params and "pair_mode" not in source_selector_params:
			source_selector_params["pair_mode"] = params.get("source_selector_mode")
		
		self.image_paths = list(image_paths)
		self.labels = [int(label) for label in labels]
		self.resolution = int(resolution)
		self.patch_size = int(params.get("patch_size", 14))
		self.min_k = int(params.get("min_k", 2))
		self.max_k = int(params.get("max_k", 4))
		if not self.image_paths:
			raise ValueError("PASMixAugmentation requires a non-empty image pool.")
		if len(self.image_paths) != len(self.labels):
			raise ValueError("image_paths and labels must have the same length.")
		if self.min_k < 2:
			raise ValueError("PASMix requires at least 2 regions.")
		if self.max_k < self.min_k:
			raise ValueError("max_k must be greater than or equal to min_k.")
		if self.max_k > len(self.image_paths):
			raise ValueError(
				f"PASMix requires at least {self.max_k} images, got {len(self.image_paths)}."
			)
		max_patch_size = self.resolution // 2
		if self.patch_size > 0 and (self.patch_size < 2 or self.patch_size > max_patch_size):
			raise ValueError(
				f"patch_size({self.patch_size}) must be in [2, resolution/2={max_patch_size}] when fixed."
			)
		if self.patch_size > 0 and self.resolution % self.patch_size != 0:
			raise ValueError(
				f"resolution({self.resolution}) must be divisible by patch_size({self.patch_size})."
			)

		self.patch_selector = PatchSelector(resolution=self.resolution, patch_size=self.patch_size)
		self.mask_generator = MaskGenerator(resolution=self.resolution, parameter=mask_params)
		self.image_blender = ImageBlender(resolution=self.resolution)
		self.image_shuffle = ImageShuffle(
			resolution=self.resolution,
			parameter=shuffle_params,
		)
		self.source_selector = SourceSelector(
			image_paths=self.image_paths,
			labels=self.labels,
			load_image_fn=load_image_fn,
			resolution=self.resolution,
			image_perturbation_parameter=perturbation_params,
			source_selector_parameter=source_selector_params,
		)

	def __call__(self) -> PASMixSample:
		patch_size = int(self.patch_selector())
		num_regions = random.randint(self.min_k, self.max_k)

		selected_images, selected_paths, selected_labels = self.source_selector(num_regions)

		mask = self.mask_generator(
			patch_size=patch_size,
			num_regions=num_regions,
		)

		mixed_image, mask_label_ratio = self.image_blender(
			selected_images=selected_images,
			selected_labels=selected_labels,
			mask=mask,
		)

		# Recover patch-level labels from expanded full-resolution mask.
		patch_label = mask[::patch_size, ::patch_size].astype(np.int64)
		mixed_image, patch_label = self.image_shuffle(
			mixed_image=mixed_image,
			patch_label=patch_label,
			patch_size=patch_size,
		)
		selected_label_array = np.asarray(selected_labels, dtype=np.int64)
		patch_domain_label = selected_label_array[patch_label]

		source_domain_label = np.full((4,), -1, dtype=np.int64)
		for image_index, domain_label in enumerate(selected_labels):
			if image_index >= 4:
				break
			source_domain_label[image_index] = int(domain_label)

		return PASMixSample(
			image=mixed_image,
			label=1,
			fake_ratio_label=float(mask_label_ratio),
			patch_label=patch_label,
			patch_domain_label=patch_domain_label,
			source_domain_label=source_domain_label,
			selected_paths=selected_paths,
			selected_labels=selected_labels,
		)
