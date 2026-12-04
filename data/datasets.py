"""Training and test datasets of VTC."""

import glob
import math
import os
import random

import albumentations
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.frames import read_clip, read_frames, unusable_reason
from data.sampling import CLIP_LEN, has_valid_shot, sample_clip, value_is_true

MAX_VIDEOS_PER_CLASS = 1000
NORMALIZE = albumentations.Normalize(
    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
    max_pixel_value=255.0, p=1.0)


def load_manifest(path, frame_root=None):
    """Read a manifest and keep the videos that support shot sampling.

    Relative frame folders are joined with `frame_root`.
    """
    data = pd.read_csv(path)
    keep = ((data['frame_len'] >= CLIP_LEN)
            & data['timestamp_valid'].map(value_is_true)
            & data['shot_sampling_valid'].map(value_is_true))
    data = data[keep].reset_index(drop=True)
    data = data[data.apply(has_valid_shot, axis=1)].reset_index(drop=True)
    if frame_root:
        data['content_path'] = [
            p if os.path.isabs(p) else os.path.join(frame_root, p)
            for p in data['content_path'].astype(str)]
    return data


def build_train_transform(augmentation):
    """Clip-level augmentation: the same flips and degradation strength are
    applied to all frames of a clip."""
    transforms = []
    if random.random() < 0.5:
        transforms.append(albumentations.HorizontalFlip(p=1.0))
    if random.random() < 0.5:
        transforms.append(albumentations.VerticalFlip(p=1.0))
    if random.random() < augmentation['degradation_probability']:
        degradation = random.choice(('jpeg', 'noise', 'blur'))
        if degradation == 'jpeg':
            low, high = augmentation['jpeg_quality']
            quality = random.randint(int(low), int(high))
            transforms.append(albumentations.ImageCompression(
                quality_range=(quality, quality), p=1.0))
        elif degradation == 'noise':
            low, high = augmentation['noise_std']
            std = random.uniform(float(low), float(high)) / 255.0
            transforms.append(albumentations.GaussNoise(
                std_range=(std, std), p=1.0))
        else:
            low, high = augmentation['blur_sigma']
            sigma = random.uniform(float(low), float(high))
            kernel = max(3, 2 * int(math.ceil(2.0 * sigma)) + 1)
            transforms.append(albumentations.GaussianBlur(
                blur_limit=(kernel, kernel), sigma_limit=(sigma, sigma),
                p=1.0))
    transforms.append(NORMALIZE)
    return albumentations.Compose(transforms)


class TrainDataset(Dataset):
    """All manifests of a folder, balanced to equal numbers of real and
    generated videos; a new balanced subset is drawn for every epoch."""

    def __init__(self, manifest_dir, frame_root, augmentation):
        paths = sorted(glob.glob(os.path.join(manifest_dir, '*.csv')))
        if not paths:
            raise FileNotFoundError(f'No manifests in {manifest_dir}')
        self.df = pd.concat([load_manifest(p, frame_root) for p in paths],
                            ignore_index=True)
        self.augmentation = augmentation
        positive = self.df.index[self.df['label'] == 1].tolist()
        negative = self.df.index[self.df['label'] == 0].tolist()
        count = min(len(positive), len(negative))
        self.indices = random.sample(positive, count) + \
            random.sample(negative, count)
        random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.df.iloc[self.indices[index]]
        frames = read_clip(row['content_path'], sample_clip(row, train=True),
                           build_train_transform(self.augmentation))
        if frames is None:
            return self[random.randrange(len(self))]
        return frames, torch.FloatTensor([int(row['label'])])


def build_degradation(kind, level, seed):
    """Test-time degradation of every frame of a clip with a fixed seed.

    kind: 'blur' (Gaussian blur, sigma = level), 'jpeg' (JPEG compression,
    quality = level), or 'noise' (Gaussian noise, std = level / 255).
    """
    if kind == 'blur':
        kernel = max(3, 2 * int(level) + 1)
        transform = albumentations.GaussianBlur(
            blur_limit=(kernel, kernel), sigma_limit=(level, level), p=1.0)
    elif kind == 'jpeg':
        transform = albumentations.ImageCompression(
            quality_range=(level, level), p=1.0)
    elif kind == 'noise':
        std = float(level) / 255.0
        transform = albumentations.GaussNoise(std_range=(std, std), p=1.0)
    else:
        raise ValueError(f'Unknown degradation: {kind}')
    return albumentations.Compose([transform], seed=seed)


class TestDataset(Dataset):
    """One generated collection and an equal number of real videos (at most
    1,000 each, in manifest order). Shots and frames are fixed by `seed`.
    With `degradation` = (kind, level), every frame is degraded after
    resizing, with seed `seed` + video index.

    `replace_unreadable` sets what happens to a video whose clip cannot be
    used (see `read_frames`). True, for validation during training: the next
    video is read instead. False, for testing (test_vtc.py): every item is
    (frames, label, index, reason) for row `index` of `df`; an unusable video
    gives empty frames and the reason, and is never replaced."""

    def __init__(self, fake_manifest, real_manifest, frame_root=None,
                 seed=42, degradation=None, replace_unreadable=True):
        fake = load_manifest(fake_manifest, frame_root)
        real = load_manifest(real_manifest, frame_root)
        count = min(len(fake), len(real), MAX_VIDEOS_PER_CLASS)
        if count == 0:
            raise ValueError(f'No usable videos in {fake_manifest}')
        self.df = pd.concat([real.head(count), fake.head(count)],
                            ignore_index=True)
        self.seed = seed
        self.degradation = degradation
        self.replace_unreadable = replace_unreadable

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        """uint8 frames and label (and, for testing, index and reason)."""
        row = self.df.iloc[index]
        transform = (build_degradation(*self.degradation, self.seed + index)
                     if self.degradation else None)
        indices = sample_clip(row, train=False, seed=self.seed)
        frames = read_frames(row['content_path'], indices, transform)
        label = torch.FloatTensor([int(row['label'])])
        if not self.replace_unreadable:
            if frames is None:
                return (torch.zeros(0, dtype=torch.uint8), label, index,
                        unusable_reason(row['content_path'], indices))
            return frames, label, index, ''
        if frames is None:   # unreadable video: use the next one
            return self[(index + 1) % len(self)]
        return frames, label
