"""Build one CSV manifest per collection from decoded frame folders.

Input:  <dataset>/frames/<collection>/<video_id>/ and <dataset>/video/
Output: <dataset>/csv_raw/<collection>.csv with frame counts and timestamps.
"""

import os
import re
import json
import math
import shutil
import argparse
import subprocess
from statistics import median
from concurrent.futures import ThreadPoolExecutor

import pandas as pd


DEFAULT_FRAME_FOLDER = 'frames'
DEFAULT_CSV_FOLDER = 'csv_raw'
VIDEO_FOLDER = 'video'
IMAGE_EXTS = ('.png', '.jpg', '.jpeg')
VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.mpeg', '.mpg', '.wmv', '.flv', '.gif')
TIMESTAMP_SIDECAR = '.frame_timestamps.json'


def parse_rational(value):
    text = str(value or '').strip()
    if not text or text == 'N/A':
        return float('nan')
    try:
        if '/' in text:
            numerator, denominator = text.split('/', 1)
            denominator = float(denominator)
            return float(numerator) / denominator if denominator != 0 else float('nan')
        return float(text)
    except (TypeError, ValueError):
        return float('nan')


def parse_float(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


def get_frame_number(file_name):
    file_stem = os.path.splitext(file_name)[0]
    match = re.match(r'(\d+)', file_stem)
    if match:
        return 0, int(match.group(1))
    return 1, file_name.lower()


def list_frame_files(folder_path):
    image_files = []
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path) and os.path.splitext(file_name)[1].lower() in IMAGE_EXTS:
            image_files.append(file_name)
    image_files.sort(key=get_frame_number)
    return image_files


def find_source_video(frame_path, frames_root, video_root):
    relative_path = os.path.relpath(frame_path, frames_root)
    source_stem = os.path.join(video_root, relative_path)
    if os.path.isfile(source_stem):
        return os.path.abspath(source_stem)

    parent = os.path.dirname(source_stem)
    video_name = os.path.basename(source_stem)
    if not os.path.isdir(parent):
        return None

    candidates = []
    for entry in os.scandir(parent):
        stem, extension = os.path.splitext(entry.name)
        if entry.is_file() and stem == video_name and extension.lower() in VIDEO_EXTS:
            candidates.append(entry.path)
    if not candidates:
        return None
    return os.path.abspath(sorted(candidates)[0])


def probe_video(video_path, ffprobe_bin, timeout):
    command = [
        ffprobe_bin,
        '-v', 'error',
        '-select_streams', 'v:0',
        '-show_frames',
        '-show_entries',
        'stream=avg_frame_rate,r_frame_rate,time_base,nb_frames,width,height,duration:'
        'format=duration:frame=best_effort_timestamp_time',
        '-of', 'json',
        video_path,
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    payload = json.loads(completed.stdout)
    streams = payload.get('streams') or []
    if not streams:
        raise RuntimeError('ffprobe found no video stream')

    stream = streams[0]
    avg_fps = parse_rational(stream.get('avg_frame_rate'))
    nominal_fps = parse_rational(stream.get('r_frame_rate'))
    source_fps = avg_fps if math.isfinite(avg_fps) and avg_fps > 0 else nominal_fps

    duration = parse_float(stream.get('duration'))
    if not math.isfinite(duration) or duration <= 0:
        duration = parse_float((payload.get('format') or {}).get('duration'))

    timestamps = []
    for frame in payload.get('frames') or []:
        timestamp = parse_float(frame.get('best_effort_timestamp_time'))
        if math.isfinite(timestamp):
            timestamps.append(timestamp)

    source_frame_count = stream.get('nb_frames')
    try:
        source_frame_count = int(source_frame_count)
    except (TypeError, ValueError):
        source_frame_count = len(timestamps)

    return {
        'source_fps': source_fps,
        'nominal_fps': nominal_fps,
        'duration': duration,
        'source_frame_count': source_frame_count,
        'width': int(stream.get('width') or 0),
        'height': int(stream.get('height') or 0),
        'time_base': str(stream.get('time_base') or ''),
        'timestamps': timestamps,
    }


def load_extracted_timestamps(frame_path, source_video, frame_files):
    sidecar_path = os.path.join(frame_path, TIMESTAMP_SIDECAR)
    if not os.path.isfile(sidecar_path):
        return None

    with open(sidecar_path, 'r', encoding='utf-8') as sidecar_file:
        payload = json.load(sidecar_file)

    if payload.get('version') != 1:
        raise ValueError(f'unsupported timestamp sidecar version: {payload.get("version")}')
    if payload.get('frame_files') != frame_files:
        raise ValueError('timestamp sidecar frame list does not match extracted images')

    source_stat = os.stat(source_video)
    if payload.get('source_size') != source_stat.st_size:
        raise ValueError('timestamp sidecar source size does not match source video')
    if payload.get('source_mtime_ns') != source_stat.st_mtime_ns:
        raise ValueError('timestamp sidecar source modification time does not match source video')

    timestamps = [parse_float(value) for value in payload.get('frame_timestamps', [])]
    if len(timestamps) != len(frame_files):
        raise ValueError(
            f'timestamp sidecar count mismatch: extracted={len(frame_files)}, '
            f'timestamps={len(timestamps)}'
        )
    if not all(math.isfinite(timestamp) for timestamp in timestamps):
        raise ValueError('timestamp sidecar contains missing or invalid timestamps')
    if not all(
            timestamps[index + 1] > timestamps[index]
            for index in range(len(timestamps) - 1)):
        raise ValueError('timestamp sidecar timestamps are not strictly increasing')
    return timestamps, str(payload.get('decode_mode') or 'native_passthrough')


def detect_variable_fps(timestamps):
    intervals = [
        timestamps[index + 1] - timestamps[index]
        for index in range(len(timestamps) - 1)
        if timestamps[index + 1] > timestamps[index]
    ]
    if len(intervals) < 2:
        return False
    middle = median(intervals)
    if middle <= 0:
        return True
    return max(abs(interval - middle) / middle for interval in intervals) > 0.02


def build_metadata(frame_path, frames_root, video_root, is_real,
                   ffprobe_bin, timeout):
    frame_files = list_frame_files(frame_path)
    if not frame_files:
        return None

    frame_len = len(frame_files)
    content_path = os.path.abspath(frame_path)
    source_video = find_source_video(content_path, frames_root, video_root)
    label = 0 if is_real else 1
    metadata_error = ''

    source_fps = float('nan')
    nominal_fps = float('nan')
    duration = float('nan')
    source_frame_count = 0
    width = 0
    height = 0
    time_base = ''
    timestamps = []
    timestamp_source = 'ffprobe'
    timestamp_decode_mode = 'ffprobe'

    if source_video is None:
        metadata_error = 'source video not found'
    else:
        try:
            metadata = probe_video(source_video, ffprobe_bin, timeout)
            source_fps = metadata['source_fps']
            nominal_fps = metadata['nominal_fps']
            duration = metadata['duration']
            source_frame_count = metadata['source_frame_count']
            width = metadata['width']
            height = metadata['height']
            time_base = metadata['time_base']
            timestamps = metadata['timestamps']
        except Exception as error:
            metadata_error = f'{type(error).__name__}: {error}'

        try:
            extracted_timestamps, decode_mode = load_extracted_timestamps(
                content_path, source_video, frame_files
            ) or (None, None)
            if extracted_timestamps is not None:
                timestamps = extracted_timestamps
                timestamp_source = 'extraction_sidecar'
                timestamp_decode_mode = decode_mode
        except Exception as error:
            timestamps = []
            timestamp_source = 'invalid_sidecar'
            timestamp_decode_mode = 'invalid_sidecar'
            metadata_error = f'{type(error).__name__}: {error}'

    timestamp_count = len(timestamps)
    timestamps_increasing = all(
        timestamps[index + 1] > timestamps[index]
        for index in range(timestamp_count - 1)
    )
    frame_count_match = timestamp_count == frame_len
    source_frame_count_match = source_frame_count <= 0 or source_frame_count == frame_len
    timestamp_valid = frame_count_match and timestamps_increasing and timestamp_count > 1

    if not metadata_error and not timestamp_valid:
        if timestamp_count != frame_len:
            metadata_error = (
                f'frame/timestamp count mismatch: extracted={frame_len}, '
                f'timestamps={timestamp_count}'
            )
        else:
            metadata_error = 'frame timestamps are missing or not strictly increasing'

    if timestamp_valid:
        archive_duration = timestamps[-1] - timestamps[0]
        archive_fps = (frame_len - 1) / archive_duration if archive_duration > 0 else float('nan')
        first_timestamp = timestamps[0]
        last_timestamp = timestamps[-1]
    else:
        archive_fps = frame_len / duration if math.isfinite(duration) and duration > 0 else float('nan')
        first_timestamp = float('nan')
        last_timestamp = float('nan')

    if not math.isfinite(source_fps) or source_fps <= 0:
        source_fps = archive_fps

    fps_consistent = (
        math.isfinite(source_fps)
        and source_fps > 0
        and math.isfinite(archive_fps)
        and abs(archive_fps - source_fps) / source_fps <= 0.02
    )

    metadata_valid = (
        source_video is not None
        and math.isfinite(source_fps)
        and source_fps > 0
        and math.isfinite(duration)
        and duration > 0
        and timestamp_valid
    )

    relative_path = os.path.relpath(content_path, frames_root)
    frame_seq = [get_frame_number(file_name)[1] for file_name in frame_files]
    return {
        'dataset': relative_path.split(os.sep)[0],
        'video_id': os.path.basename(content_path),
        'content_path': content_path,
        'video_path': source_video or '',
        'image_path': os.path.join(content_path, frame_files[0]),
        'type_id': 'Real Video' if is_real else 'AI Video',
        'label': label,
        'frame_len': frame_len,
        'frame_seq': json.dumps(frame_seq, separators=(',', ':')),
        'source_fps': source_fps,
        'nominal_fps': nominal_fps,
        'duration': duration,
        'source_frame_count': source_frame_count,
        'timestamp_count': timestamp_count,
        'frame_count_match': frame_count_match,
        'source_frame_count_match': source_frame_count_match,
        'frame_timestamps': json.dumps(timestamps, separators=(',', ':')),
        'timestamp_source': timestamp_source,
        'timestamp_decode_mode': timestamp_decode_mode,
        'timestamp_valid': timestamp_valid,
        'first_timestamp': first_timestamp,
        'last_timestamp': last_timestamp,
        'archive_fps': archive_fps,
        'fps_consistent': fps_consistent,
        'is_vfr': detect_variable_fps(timestamps) if timestamp_valid else False,
        'width': width,
        'height': height,
        'time_base': time_base,
        'metadata_valid': metadata_valid,
        'metadata_error': metadata_error,
    }


def collect_frame_paths(folder_path):
    frame_paths = []
    for root, dirs, files in os.walk(folder_path):
        dirs.sort()
        if any(os.path.splitext(file_name)[1].lower() in IMAGE_EXTS for file_name in files):
            frame_paths.append(root)
    return sorted(frame_paths)


def main(is_real, dataset_path, folder_paths, frame_folder=DEFAULT_FRAME_FOLDER,
         csv_folder=DEFAULT_CSV_FOLDER, workers=4, ffprobe_bin='ffprobe', timeout=60.0, video_root=None):
    dataset_path = os.path.abspath(dataset_path)
    frames_root = os.path.join(dataset_path, frame_folder)
    video_root = (
        os.path.abspath(video_root)
        if video_root else os.path.join(dataset_path, VIDEO_FOLDER)
    )
    csv_root = os.path.join(dataset_path, csv_folder)

    if workers < 1:
        raise ValueError('workers must be at least 1')
    if not os.path.isdir(video_root):
        raise FileNotFoundError(f'Video root not found: {video_root}')
    if shutil.which(ffprobe_bin) is None:
        raise FileNotFoundError(f'ffprobe executable not found: {ffprobe_bin}')

    for folder in folder_paths:
        folder_path = os.path.join(frames_root, folder)
        csv_path = os.path.join(csv_root, folder + '.csv')
        if not os.path.isdir(folder_path):
            print(f'[ERROR] Frame folder not found: {folder_path}', flush=True)
            continue

        frame_paths = collect_frame_paths(folder_path)
        if not frame_paths:
            print(f'[ERROR] No frame images found in: {folder_path}', flush=True)
            continue

        def process(frame_path):
            return build_metadata(
                frame_path, frames_root, video_root, is_real,
                ffprobe_bin, timeout
            )

        rows = []
        print(f'[START] {folder}: probe {len(frame_paths)} videos with {workers} workers', flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, row in enumerate(executor.map(process, frame_paths), start=1):
                if row is not None:
                    rows.append(row)
                if index % 100 == 0 or index == len(frame_paths):
                    print(f'[PROGRESS] {folder}: {index}/{len(frame_paths)}', flush=True)

        if not rows:
            print(f'[ERROR] No valid frame folders found in: {folder_path}', flush=True)
            continue

        metadata_valid_count = sum(bool(row['metadata_valid']) for row in rows)
        error_rows = [row for row in rows if row['metadata_error']]

        os.makedirs(csv_root, exist_ok=True)
        temporary_path = csv_path + '.tmp'
        pd.DataFrame(rows).to_csv(temporary_path, encoding='utf-8', index=False)
        os.replace(temporary_path, csv_path)

        print(
            f'[DONE] {folder}: {len(rows)} videos -> {csv_path} | '
            f'metadata={metadata_valid_count}/{len(rows)}',
            flush=True,
        )
        if error_rows:
            print(f'[WARN] {folder}: {len(error_rows)} metadata errors; rows kept with metadata_valid=False', flush=True)
            for row in error_rows[:10]:
                print(f"       {row['video_id']}: {row['metadata_error']}", flush=True)


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() == 'true':
        return True
    if value.lower() == 'false':
        return False
    raise argparse.ArgumentTypeError(f'Boolean value expected. Got: {value}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build CSV manifests with native frame timestamps.')
    parser.add_argument('--is-real', type=str2bool, required=True,
                        help='Specify whether videos are real: True or False')
    parser.add_argument('--dataset-path', type=str, required=True,
                        help='Path to the dataset directory')
    parser.add_argument('--video-root', type=str, default=None,
                        help='Optional relocated video folder containing dataset subfolders')
    parser.add_argument('--folders', nargs='+', required=True,
                        help='Frame folders to process')
    parser.add_argument('--frame-folder', type=str, default=DEFAULT_FRAME_FOLDER,
                        help=f'Frame folder under dataset path (default: {DEFAULT_FRAME_FOLDER})')
    parser.add_argument('--csv-folder', type=str, default=DEFAULT_CSV_FOLDER,
                        help=f'CSV output folder under dataset path (default: {DEFAULT_CSV_FOLDER})')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of concurrent ffprobe processes (default: 4)')
    parser.add_argument('--ffprobe-bin', type=str, default='ffprobe',
                        help='ffprobe executable name or path')
    parser.add_argument('--timeout', type=float, default=60.0,
                        help='ffprobe timeout per video in seconds (default: 60)')
    args = parser.parse_args()

    main(
        args.is_real,
        args.dataset_path,
        args.folders,
        args.frame_folder,
        args.csv_folder,
        args.workers,
        args.ffprobe_bin,
        args.timeout,
        args.video_root,
    )
