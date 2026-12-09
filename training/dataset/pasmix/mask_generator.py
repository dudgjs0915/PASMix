import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


class MaskGenerator:
    def __init__(self, resolution: int, parameter: dict | None = None):
        self.resolution = resolution
        params = dict(parameter or {})
        self.mode = str(params.get("mode", "manhattan"))
        if self.mode not in ["manhattan", "random"]:
            raise ValueError(f"Unsupported mask mode: '{self.mode}'.")
        self.shape_warp_prob = float(params.get("shape_warp_prob", 0.9))
        self.shape_warp_strength = float(params.get("shape_warp_strength", 1.0))
        self.region_bias_strength = float(params.get("region_bias_strength", 1.5))
        print(f"[PASMix] Initialized MaskGenerator with resolution={self.resolution}, mode='{self.mode}'")

    def __call__(self, patch_size: int, num_regions: int = 2) -> np.ndarray:
        grid_size = self.resolution // patch_size

        if self.mode == "manhattan":
            grid_mask = self.build_manhattan_voronoi_mask(
                num_regions=num_regions,
                grid_size=grid_size,
                shape_warp_prob=self.shape_warp_prob,
                shape_warp_strength=self.shape_warp_strength,
                region_bias_strength=self.region_bias_strength,
            )
            return self._expand_grid_mask_to_resolution(grid_mask=grid_mask, patch_size=patch_size)
        elif self.mode == "random":
            grid_mask = self.build_random_single_grid_mask(grid_size=grid_size)
            return self._expand_grid_mask_to_resolution(grid_mask=grid_mask, patch_size=patch_size)
        else:
            raise ValueError(f"Unsupported mask mode: '{self.mode}'.")

    def _expand_grid_mask_to_resolution(self, grid_mask: np.ndarray, patch_size: int) -> np.ndarray:
        # Expand each grid cell into a patch_size x patch_size block to preserve labels exactly.
        return np.repeat(np.repeat(grid_mask, patch_size, axis=0), patch_size, axis=1)

    def build_manhattan_voronoi_mask(self, 
        num_regions: int, 
        grid_size: int, 
        shape_warp_prob: float = 0.9,
        shape_warp_strength: float = 1.0,
        region_bias_strength: float = 1.5) -> np.ndarray:
        seeds: List[Tuple[int, int]] = []
        used = set()
        while len(seeds) < num_regions:
            seed_y = random.randrange(grid_size)
            seed_x = random.randrange(grid_size)
            if (seed_y, seed_x) in used:
                continue
            used.add((seed_y, seed_x))
            seeds.append((seed_y, seed_x))

        grid_y, grid_x = np.indices((grid_size, grid_size))
        warped_grid_y = grid_y.astype(np.float32)
        warped_grid_x = grid_x.astype(np.float32)

        if shape_warp_strength > 0 and random.random() < shape_warp_prob:
            noise_h = max(2, grid_size // 3)
            noise_w = max(2, grid_size // 3)
            disp_y = np.random.uniform(-1.0, 1.0, size=(noise_h, noise_w)).astype(np.float32)
            disp_x = np.random.uniform(-1.0, 1.0, size=(noise_h, noise_w)).astype(np.float32)
            disp_y = cv2.resize(disp_y, (grid_size, grid_size), interpolation=cv2.INTER_CUBIC)
            disp_x = cv2.resize(disp_x, (grid_size, grid_size), interpolation=cv2.INTER_CUBIC)

            max_shift = shape_warp_strength * max(1.0, grid_size * 0.45)
            warped_grid_y = warped_grid_y + (disp_y * max_shift)
            warped_grid_x = warped_grid_x + (disp_x * max_shift)

        region_bias = np.random.uniform(0.0, region_bias_strength, size=(num_regions,)).astype(np.float32)
        distances = []
        for region_index, (seed_y, seed_x) in enumerate(seeds):
            region_distance = np.abs(warped_grid_y - seed_y) + np.abs(warped_grid_x - seed_x)
            if region_bias_strength > 0:
                region_distance = region_distance - region_bias[region_index]
            distances.append(region_distance)

        distance_stack = np.stack(distances, axis=-1)
        return np.argmin(distance_stack, axis=-1).astype(np.int64)

    def build_random_single_grid_mask(self, grid_size: int) -> np.ndarray:
        total_grids = grid_size * grid_size
        selected_count = random.randint(1, total_grids-1)
        selected_indices = random.sample(range(total_grids-1), selected_count)

        grid_mask = np.zeros((grid_size, grid_size), dtype=np.int64)
        for selected_index in selected_indices:
            selected_y = selected_index // grid_size
            selected_x = selected_index % grid_size
            grid_mask[selected_y, selected_x] = 1
        return grid_mask


if __name__ == "__main__":
    resolution = 336
    patch_size = 14
    num_samples = 8
    out_dir = Path("./mask_samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    generator = MaskGenerator(
        resolution=resolution,
        parameter={
            "mode": "random",
        },
    )

    for index in range(num_samples):
        mask = generator(patch_size=patch_size, num_regions=4)
        # Scale class ids for grayscale preview.
        denom = max(1, int(mask.max()))
        mask_preview = ((mask.astype(np.float32) / float(denom)) * 255.0).astype(np.uint8)
        save_path_grid = out_dir / f"mask_{index:03d}_grid.png"
        cv2.imwrite(str(save_path_grid), mask_preview)

    print(f"Saved {num_samples} masks to {out_dir.resolve()}")
        