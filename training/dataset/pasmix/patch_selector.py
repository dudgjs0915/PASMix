import random
from typing import Tuple


class PatchSelector:
    def __init__(self, resolution: int, patch_size: int = 0):
        self.resolution = resolution
        if patch_size == 0: # Resolution-based auto patch size selection
            self.candidate_patch_sizes = self._build_auto_patch_size_candidates()
        else: # User-specified patch size
            self.candidate_patch_sizes = (patch_size,)
        print(f"[PASMix] Initialized PatchSelector with resolution={self.resolution}, patch_size={patch_size}, candidate_patch_sizes={self.candidate_patch_sizes}")

    def __call__(self) -> int:
        if not self.candidate_patch_sizes:
            raise ValueError(
                f"resolution({self.resolution}) has no valid patch sizes. "
                "Need multiples of 14 that divide resolution and are smaller than resolution."
            )
        return random.choice(self.candidate_patch_sizes)

    def _build_auto_patch_size_candidates(self) -> Tuple[int, ...]:
        # Auto patch sizes: multiples of 14 that divide resolution, excluding resolution itself.
        candidates = [
            size
            for size in range(14, self.resolution, 14)
            if self.resolution % size == 0
        ]
        return tuple(candidates)
        

if __name__ == "__main__":
    selector = PatchSelector(resolution=336, patch_size=0)
    print(selector())
    print(selector())
    print(selector())
    print(selector())

    selector_fixed = PatchSelector(resolution=336, patch_size=64)
    print(selector_fixed())
    print(selector_fixed())