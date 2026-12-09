from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


class ImageBlender:
    def __init__(self, resolution: int):
        self.resolution = int(resolution)
        print(f"[PASMix] Initialized ImageBlender with resolution={self.resolution}")

    def __call__(
        self,
        selected_images: Sequence[np.ndarray],
        selected_labels: Sequence[int],
        mask: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        output = np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
        label_values = np.asarray(selected_labels, dtype=np.float32)

        for image_index, image in enumerate(selected_images):
            output[mask == image_index] = image[mask == image_index]

        mask_label_ratio = 0.0
        total_pixels = float(mask.size)
        for image_index, label_value in enumerate(label_values):
            region_ratio = float(np.count_nonzero(mask == image_index)) / total_pixels
            mask_label_ratio += region_ratio * float(label_value)

        return output, mask_label_ratio


if __name__ == "__main__":
    from mask_generator import MaskGenerator

    resolution = 336
    patch_size = 14
    out_dir = Path("./blend_samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    def load_example_rgb(image_path: Path, image_resolution: int) -> np.ndarray:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        bgr = cv2.resize(bgr, (image_resolution, image_resolution), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    examples_dir = Path(__file__).resolve().parent / "examples"
    # real_image = load_example_rgb(examples_dir / "real_0.jpg", resolution)
    # fake_image = load_example_rgb(examples_dir / "fake_0.jpg", resolution)
    # real_image = load_example_rgb(examples_dir / "real_1.jpg", resolution)
    # fake_image = load_example_rgb(examples_dir / "real_2.jpg", resolution)
    real_image = load_example_rgb(examples_dir / "fake_1.jpg", resolution)
    fake_image = load_example_rgb(examples_dir / "fake_2.jpg", resolution)

    generator = MaskGenerator(
        resolution=resolution,
        parameter={
            "mode": "manhattan",
        },
    )
    blender = ImageBlender(resolution=resolution)

    for num_regions in (2, 4):
        case_dir = out_dir / f"regions_{num_regions}"
        case_dir.mkdir(parents=True, exist_ok=True)
        if num_regions == 2:
            selected_images = [real_image, fake_image]
        else:
            selected_images = [real_image, fake_image, real_image, fake_image]

        for index in range(8):
            mask = generator(patch_size=patch_size, num_regions=num_regions)
            selected_labels = [1, 0] if num_regions == 2 else [1, 0, 1, 0]
            blended, mask_label_ratio = blender(
                selected_images=selected_images,
                selected_labels=selected_labels,
                mask=mask,
            )

            # Preview mask labels as grayscale.
            mask_preview = (mask.astype(np.float32) / max(1, int(mask.max())) * 255.0).astype(np.uint8)

            cv2.imwrite(str(case_dir / f"mask_{index:03d}_{mask_label_ratio:.4f}.png"), mask_preview)
            cv2.imwrite(str(case_dir / f"blend_{index:03d}_{mask_label_ratio:.4f}.png"), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
            print(f"num_regions={num_regions}, sample={index}, mask_label_ratio={mask_label_ratio:.4f}")

    print(f"Saved blend samples to {out_dir.resolve()}")