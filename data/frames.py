"""Read the frames of a clip: black-border removal and resizing to 224x224."""

import os
import re

import cv2
import numpy as np
import torch

FRAME_EXTS = ('.png', '.jpg', '.jpeg')
FRAME_SIZE = 224


def frame_number(file_name):
    match = re.match(r'(\d+)', file_name)
    return int(match.group(1)) if match else float('inf')


def list_frames(folder):
    """Frame files of a folder, ordered by their frame number."""
    return sorted([
        name for name in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, name))
        and os.path.splitext(name)[1].lower() in FRAME_EXTS
    ], key=frame_number)


def detect_black_border(image):
    """(left, right, top, bottom) of the non-black content, or None if the
    content is smaller than 8 pixels in either direction."""
    height, width = image.shape[:2]
    left, right = 0, width - 1
    for col in range(width):
        if np.mean(image[:, col]) > 0.1:
            left = col
            break
    for col in range(width - 1, 0, -1):
        if np.mean(image[:, col]) > 0.1:
            right = col
            break
    top, bottom = 0, height - 1
    for row in range(height):
        if np.mean(image[row, :]) > 0.1:
            top = row
            break
    for row in range(height - 1, 0, -1):
        if np.mean(image[row, :]) > 0.1:
            bottom = row
            break
    if abs(left - right) < 8 or abs(top - bottom) < 8:
        return None
    return left, right, top, bottom


def crop_and_resize(images, size=FRAME_SIZE):
    """Crop every frame with the border box of the first frame and resize it.
    Returns None for unusable clips."""
    border = None
    output = []
    for image in images:
        if image is None:
            return None
        height, width = image.shape[:2]
        if height > 6 * width or width > 6 * height:
            return None
        if border is None:
            border = detect_black_border(image)
            if border is None:
                return None
        left, right, top, bottom = border
        output.append(cv2.resize(image[top:bottom, left:right], (size, size),
                                 interpolation=cv2.INTER_LINEAR))
    return output


def read_clip(folder, indices, transform, size=FRAME_SIZE):
    """Training: read the frames `indices` of a folder as a normalized
    (T, 3, size, size) tensor.

    Frames stay in the BGR order of OpenCV. `transform` is an albumentations
    pipeline, ending with normalization, applied to every frame with the same
    parameters. Returns None if the clip cannot be read.
    """
    names = list_frames(folder)
    if indices[0] < 0 or indices[-1] >= len(names):
        return None
    images = [cv2.imread(os.path.join(folder, names[i])) for i in indices]
    frames = crop_and_resize(images, size)
    if frames is None:
        return None
    return torch.stack([
        torch.from_numpy(transform(image=frame)['image'].transpose(2, 0, 1))
        for frame in frames
    ])


def read_frames(folder, indices, transform=None, size=FRAME_SIZE):
    """Testing: read the frames `indices` of a folder as a uint8 tensor
    (T, size, size, 3) in BGR order, which is normalized on the GPU
    (data/normalize.py). `transform` is an optional degradation applied to
    every resized frame. Returns None if the clip cannot be read.
    """
    names = list_frames(folder)
    if indices[0] < 0 or indices[-1] >= len(names):
        return None
    images = [cv2.imread(os.path.join(folder, names[i])) for i in indices]
    frames = crop_and_resize(images, size)
    if frames is None:
        return None
    if transform is not None:
        frames = [transform(image=frame)['image'] for frame in frames]
    clip = torch.from_numpy(np.stack(frames))
    if clip.dtype != torch.uint8:
        raise TypeError('Degraded frames must stay uint8')
    return clip


def unusable_reason(folder, indices):
    """Why `read_frames` returns None for the frames `indices` of a folder."""
    names = list_frames(folder)
    if indices[0] < 0 or indices[-1] >= len(names):
        return f'frame index out of range ({len(names)} frames)'
    for k, i in enumerate(indices):   # the checks of crop_and_resize
        image = cv2.imread(os.path.join(folder, names[i]))
        if image is None:
            return f'frame {names[i]} cannot be read'
        height, width = image.shape[:2]
        if height > 6 * width or width > 6 * height:
            return f'aspect ratio above 6 ({width}x{height})'
        if k == 0 and detect_black_border(image) is None:
            return 'content smaller than 8 pixels after black-border removal'
    return 'unknown'
