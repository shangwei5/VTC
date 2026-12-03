"""Shot-consistent frame sampling (Section 3.2 of the paper).

A video is described by the native timestamps of its frames and by its
detected shots. One valid shot is chosen with probability proportional to its
duration, and eight distinct frames are taken uniformly in time across it.
During training the shot is drawn at random; during validation and testing it
is fixed by a seed derived from the video name.
"""

import bisect
import hashlib
import json
import math
import random

CLIP_LEN = 8
MIN_SHOT_DURATION = 7.0 / 24.0


def value_is_true(value):
    return str(value).strip().lower() == 'true'


def parse_frame_timestamps(value):
    timestamps = [float(timestamp) for timestamp in json.loads(str(value))]
    if len(timestamps) < 2 or not all(math.isfinite(t) for t in timestamps):
        raise ValueError('frame_timestamps contains missing or invalid values')
    if not all(timestamps[i + 1] > timestamps[i]
               for i in range(len(timestamps) - 1)):
        raise ValueError('frame_timestamps must be strictly increasing')
    return timestamps


def parse_valid_shots(row, clip_len=CLIP_LEN,
                      min_duration=MIN_SHOT_DURATION):
    """Return the frame timestamps and the (start, end) indices of the shots
    with at least `clip_len` frames that span at least `min_duration` s."""
    if int(row.get('shot_schema_version', 0)) != 1:
        raise ValueError('Unsupported shot schema version')
    if not value_is_true(row.get('shot_metadata_valid', False)):
        raise ValueError(f'Invalid shot metadata: {row.get("content_path")}')
    if not value_is_true(row.get('shot_sampling_valid', False)):
        raise ValueError(f'No valid shot: {row.get("content_path")}')

    frame_count = int(row['frame_len'])
    timestamps = parse_frame_timestamps(row['frame_timestamps'])
    if len(timestamps) != frame_count:
        raise ValueError('frame_len and frame_timestamps do not match')

    shots = []
    previous_end = -1
    for item in json.loads(str(row['valid_shot_segments'])):
        if not isinstance(item, list) or len(item) != 4:
            raise ValueError('valid_shot_segments contains an invalid entry')
        start, end = int(item[0]), int(item[1])
        if start <= previous_end or end < start:
            raise ValueError('valid shots overlap or are not ordered')
        if start < 0 or end >= frame_count:
            raise ValueError('valid shot lies outside the video')
        if end - start + 1 < clip_len:
            raise ValueError(f'valid shot has fewer than {clip_len} frames')
        if not math.isclose(float(item[2]), timestamps[start],
                            rel_tol=1e-7, abs_tol=1e-6):
            raise ValueError('shot start time does not match the frames')
        if not math.isclose(float(item[3]), timestamps[end],
                            rel_tol=1e-7, abs_tol=1e-6):
            raise ValueError('shot end time does not match the frames')
        if timestamps[end] - timestamps[start] + 1e-9 >= min_duration:
            shots.append((start, end))
        previous_end = end
    if not shots:
        raise ValueError('No shot is long enough for sampling')
    return timestamps, shots


def has_valid_shot(row):
    try:
        parse_valid_shots(row)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    return True


def video_rng(content_path, seed):
    """Random generator fixed by the last two path parts and the seed."""
    parts = [part for part in
             str(content_path).replace('\\', '/').rstrip('/').split('/')
             if part]
    content_id = '/'.join(parts[-2:])
    key = f'{int(seed)}:{content_id}:shot-aware-v1'.encode('utf-8')
    value = int.from_bytes(
        hashlib.blake2b(key, digest_size=8).digest(), 'little')
    return random.Random(value)


def uniform_indices(timestamps, start, end, clip_len=CLIP_LEN):
    """Distinct frames nearest to `clip_len` equally spaced times over
    the frames start..end (inclusive)."""
    span = timestamps[end] - timestamps[start]
    if end - start + 1 < clip_len or span <= 0:
        raise ValueError('Shot is too short for uniform sampling')
    selected = []
    for k in range(clip_len):
        target = timestamps[start] + span * k / (clip_len - 1)
        lower = start if k == 0 else selected[-1] + 1
        upper = end - (clip_len - k - 1)
        position = bisect.bisect_left(timestamps, target, lower, upper + 1)
        candidates = []
        if position <= upper:
            candidates.append(position)
        if position - 1 >= lower:
            candidates.append(position - 1)
        selected.append(
            min(candidates, key=lambda i: abs(timestamps[i] - target)))
    return selected


def sample_clip(row, train, seed=42):
    """Frame indices of one shot-consistent clip of a manifest row."""
    timestamps, shots = parse_valid_shots(row)
    rng = random if train else video_rng(row['content_path'], seed)
    weights = [max(timestamps[end] - timestamps[start], 1e-6)
               for start, end in shots]
    start, end = rng.choices(shots, weights=weights, k=1)[0]
    return uniform_indices(timestamps, start, end)
