"""ImageNet normalization of uint8 frames on the GPU."""

import albumentations
import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Normalizer:
    """Map uint8 frames (..., H, W, 3) to normalized float frames
    (..., 3, H, W) on `device`.

    The 256 values of each channel are normalized once with
    albumentations.Normalize; every frame is then normalized by table look-up,
    which gives exactly the values of normalization on the CPU.
    """

    def __init__(self, device):
        values = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 3,
                           axis=2)
        table = albumentations.Normalize(
            mean=MEAN, std=STD, max_pixel_value=255.0, p=1.0
        )(image=values)['image'][:, 0, :]
        self.table = torch.from_numpy(np.ascontiguousarray(table)).to(device)
        self.channels = torch.arange(3, device=device)

    def __call__(self, frames):
        normalized = self.table[frames.long(), self.channels]
        return normalized.movedim(-1, -3).contiguous()
