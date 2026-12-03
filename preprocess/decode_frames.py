"""Decode every native frame of each video, without frame-rate conversion.

Input:  <dataset>/video/<collection>/<video_id>.<ext>
Output: <dataset>/frames/<collection>/<video_id>/<index>.jpg and a sidecar
        file with the timestamp of every frame.
"""

import os
import json
import math
import re
import shutil
import tempfile
from glob import iglob
import multiprocessing
import subprocess
import time


DEFAULT_FRAME_FOLDER = 'frames'
# Time base of the JPEG encoder. FFmpeg's default JPEG rate control depends on
# it, so it changes the compression of the frames: 'default' reproduces the
# frames of GenVideo-100K, GenVideo-Val, and AI-Artist used in the paper,
# 'filter' those of MSR-VTT. Set with --encoder-time-base.
ENCODER_TIME_BASE = 'default'
VIDEO_FOLDER = 'video'
VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.mpeg', '.mpg', '.wmv', '.flv', '.gif')
FRAME_EXTS = ('.png', '.jpg', '.jpeg')
TIMESTAMP_SIDECAR = '.frame_timestamps.json'
SHOWINFO_PATTERN = re.compile(
    r'\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*([^\s]+)'
)


def iter_video_args(dataset_path, frame_folder, folders, force, ffmpeg_bin, ffprobe_bin, probe_timeout,
                    video_root=None):
    if video_root is None:
        video_root = os.path.join(dataset_path, VIDEO_FOLDER)
    search_roots = [
        os.path.join(video_root, folder) for folder in folders
    ] if folders else [video_root]
    video_count = 0
    selected_count = 0

    for search_root in search_roots:
        if not os.path.isdir(search_root):
            print(f'[WARN] Video folder not found: {search_root}', flush=True)
            continue

        for video_path in iglob(os.path.join(search_root, '**'), recursive=True):
            if not video_path.lower().endswith(VIDEO_EXTS):
                continue

            video_count += 1
            selected_count += 1
            if video_count % 100 == 0:
                print(
                    f'[SCAN] Found {video_count} videos, selected {selected_count} ...',
                    flush=True,
                )
            yield (
                video_path, dataset_path, frame_folder, force,
                ffmpeg_bin, ffprobe_bin, probe_timeout, video_root,
            )

    print(f'[SCAN] Found {video_count} videos, selected {selected_count}.', flush=True)


def get_frame_number(file_name):
    try:
        return 0, int(os.path.splitext(file_name)[0])
    except ValueError:
        return 1, file_name.lower()


def list_frame_files(image_path):
    if not os.path.isdir(image_path):
        return []
    frame_files = [
        file_name for file_name in os.listdir(image_path)
        if os.path.isfile(os.path.join(image_path, file_name))
        and os.path.splitext(file_name)[1].lower() in FRAME_EXTS
    ]
    return sorted(frame_files, key=get_frame_number)


def probe_video_stream(video_path, ffprobe_bin, timeout):
    completed = subprocess.run(
        [
            ffprobe_bin,
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=index',
            '-of', 'json',
            video_path,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    payload = json.loads(completed.stdout)
    streams = payload.get('streams') or []
    if not streams:
        raise RuntimeError('ffprobe found no video stream')


def parse_showinfo_timestamps(stderr):
    records = {}
    for line in stderr.splitlines():
        match = SHOWINFO_PATTERN.search(line)
        if match is None:
            continue

        frame_index = int(match.group(1))
        try:
            timestamp = float(match.group(3))
        except ValueError:
            raise RuntimeError(
                f'ffmpeg returned an invalid timestamp for frame {frame_index}: '
                f'{match.group(3)}'
            )
        if not math.isfinite(timestamp):
            raise RuntimeError(
                f'ffmpeg returned a non-finite timestamp for frame {frame_index}'
            )
        if frame_index in records:
            raise RuntimeError(f'ffmpeg reported frame {frame_index} more than once')
        records[frame_index] = timestamp

    if not records:
        raise RuntimeError('ffmpeg showinfo returned no frame timestamps')

    frame_indices = sorted(records)
    if frame_indices != list(range(len(frame_indices))):
        raise RuntimeError('ffmpeg showinfo frame indices are not consecutive')

    timestamps = [records[index] for index in frame_indices]
    if not all(
            timestamps[index + 1] > timestamps[index]
            for index in range(len(timestamps) - 1)):
        raise RuntimeError('ffmpeg frame timestamps are not strictly increasing')
    return timestamps


def write_timestamp_sidecar(image_path, video_path, frame_files, timestamps,
                            decode_mode):
    source_stat = os.stat(video_path)
    payload = {
        'version': 1,
        'source_video': os.path.abspath(video_path),
        'source_size': source_stat.st_size,
        'source_mtime_ns': source_stat.st_mtime_ns,
        'frame_files': frame_files,
        'frame_timestamps': timestamps,
        'decode_mode': decode_mode,
    }
    sidecar_path = os.path.join(image_path, TIMESTAMP_SIDECAR)
    with open(sidecar_path, 'w', encoding='utf-8') as sidecar_file:
        json.dump(payload, sidecar_file, ensure_ascii=True, separators=(',', ':'))


def read_timestamp_sidecar(image_path, video_path, frame_files):
    sidecar_path = os.path.join(image_path, TIMESTAMP_SIDECAR)
    if not os.path.isfile(sidecar_path):
        return None

    try:
        with open(sidecar_path, 'r', encoding='utf-8') as sidecar_file:
            payload = json.load(sidecar_file)
    except (OSError, json.JSONDecodeError):
        return None

    if payload.get('version') != 1:
        return None
    if payload.get('frame_files') != frame_files:
        return None

    source_stat = os.stat(video_path)
    if payload.get('source_size') != source_stat.st_size:
        return None
    if payload.get('source_mtime_ns') != source_stat.st_mtime_ns:
        return None

    try:
        timestamps = [float(value) for value in payload.get('frame_timestamps', [])]
    except (TypeError, ValueError):
        return None
    if len(timestamps) != len(frame_files):
        return None
    if not all(math.isfinite(timestamp) for timestamp in timestamps):
        return None
    if not all(
            timestamps[index + 1] > timestamps[index]
            for index in range(len(timestamps) - 1)):
        return None
    return timestamps


def remove_path(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


def replace_frame_directory(temporary_path, image_path):
    backup_path = image_path + f'.backup-{os.getpid()}'
    remove_path(backup_path)

    if os.path.exists(image_path):
        os.replace(image_path, backup_path)

    try:
        os.replace(temporary_path, image_path)
    except Exception:
        if os.path.exists(backup_path) and not os.path.exists(image_path):
            os.replace(backup_path, image_path)
        raise
    else:
        remove_path(backup_path)


def append_error(video_path, error):
    with open('error.log', 'a', encoding='utf-8') as error_file:
        error_file.write(f'{video_path} error: {error}\n')


def summarize_ffmpeg_error(error):
    lines = [line.strip() for line in (error.stderr or '').splitlines() if line.strip()]
    keywords = (
        'error', 'failed', 'invalid', 'corrupt', 'non-monoton',
        'conversion', 'partial file', 'missing', 'unable',
        'could not', 'no space', 'immediate exit',
    )
    important = [
        line for line in lines
        if 'showinfo' not in line.lower()
        and any(keyword in line.lower() for keyword in keywords)
    ]
    selected = important[-6:] if important else lines[-6:]
    return ' | '.join(selected) if selected else '<no ffmpeg stderr>'


def clear_directory(path):
    for entry in os.scandir(path):
        remove_path(entry.path)


def extract_frames(video_path, output_pattern, ffmpeg_bin, recover=False):
    input_options = []
    if os.path.splitext(video_path)[1].lower() == '.gif':
        input_options.extend(['-ignore_loop', '1'])
    if recover:
        input_options.extend([
            '-fflags', '+discardcorrupt',
            '-err_detect', 'ignore_err',
        ])

    return subprocess.run(
        [
            ffmpeg_bin,
            '-nostdin',
            '-loglevel', 'info',
            *input_options,
            '-i', video_path,
            '-map', '0:v:0',
            '-vf', 'showinfo,setpts=N/TB',
            *(['-enc_time_base:v:0', 'filter']
              if ENCODER_TIME_BASE == 'filter' else []),
            '-fps_mode', 'passthrough',
            '-start_number', '1',
            output_pattern,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )


def process_video(video_path, dataset_path, frame_folder, force,
                  ffmpeg_bin, ffprobe_bin, probe_timeout, video_root=None):
    if video_root is None:
        video_root = os.path.join(dataset_path, VIDEO_FOLDER)
    relative_path = os.path.relpath(video_path, video_root)
    relative_stem = os.path.splitext(relative_path)[0]
    image_path = os.path.join(dataset_path, frame_folder, relative_stem)
    temporary_path = None

    try:
        probe_video_stream(video_path, ffprobe_bin, probe_timeout)
        existing_frame_files = list_frame_files(image_path)
        existing_frame_count = len(existing_frame_files)
        existing_timestamps = read_timestamp_sidecar(
            image_path, video_path, existing_frame_files
        )

        if not force and existing_frame_count > 0 and existing_timestamps is not None:
            print(
                f'[SKIP] {relative_stem}: {existing_frame_count} frames and timestamps verified',
                flush=True,
            )
            return 'skipped'

        if existing_frame_count > 0:
            print(
                f'[REPAIR] {relative_stem}: existing={existing_frame_count}, '
                f'timestamp_sidecar={"valid" if existing_timestamps is not None else "missing/invalid"}',
                flush=True,
            )
        else:
            print(f'[EXTRACT] {relative_stem}', flush=True)

        image_parent = os.path.dirname(image_path)
        os.makedirs(image_parent, exist_ok=True)
        temporary_path = tempfile.mkdtemp(
            prefix=f'.{os.path.basename(image_path)}.tmp-',
            dir=image_parent,
        )
        output_pattern = os.path.join(temporary_path, '%d.jpg')

        start_time = time.time()
        decode_mode = 'native_passthrough'
        try:
            completed = extract_frames(
                video_path, output_pattern, ffmpeg_bin, recover=False
            )
        except subprocess.CalledProcessError as first_error:
            print(
                f'[RECOVER] {relative_stem}: strict extraction failed; '
                f'{summarize_ffmpeg_error(first_error)}',
                flush=True,
            )
            clear_directory(temporary_path)
            completed = extract_frames(
                video_path, output_pattern, ffmpeg_bin, recover=True
            )
            decode_mode = 'discard_corrupt'

        frame_files = list_frame_files(temporary_path)
        timestamps = parse_showinfo_timestamps(completed.stderr)
        extracted_frame_count = len(frame_files)
        if extracted_frame_count != len(timestamps):
            raise RuntimeError(
                f'extracted frame/timestamp mismatch after passthrough: '
                f'extracted={extracted_frame_count}, timestamps={len(timestamps)}'
            )
        write_timestamp_sidecar(
            temporary_path, video_path, frame_files, timestamps, decode_mode
        )

        replace_frame_directory(temporary_path, image_path)
        temporary_path = None
        elapsed_time = time.time() - start_time
        print(
            f'[DONE] {relative_stem}: {extracted_frame_count} frames '
            f'({elapsed_time:.1f}s)',
            flush=True,
        )
        return 'processed'
    except subprocess.CalledProcessError as error:
        message = f'{os.path.basename(error.cmd[0])} exited with code {error.returncode}'
        message += f': {summarize_ffmpeg_error(error)}'
        append_error(video_path, message)
        print(f'[ERROR] {relative_stem}: {message}', flush=True)
        return 'error'
    except Exception as error:
        append_error(video_path, error)
        print(f'[ERROR] {relative_stem}: {error}', flush=True)
        return 'error'
    finally:
        if temporary_path is not None:
            remove_path(temporary_path)


def process_video_args(args):
    return process_video(*args)


import argparse
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract native video frames without FPS conversion.')
    parser.add_argument('--dataset-path', type=str, default='datasets',
                        help='Path to the dataset directory (default: datasets)')
    parser.add_argument('--video-root', type=str, default=None,
                        help='Optional relocated video folder containing dataset subfolders')
    parser.add_argument('--frame-folder', type=str, default=DEFAULT_FRAME_FOLDER,
                        help=f'Frame output folder under dataset path (default: {DEFAULT_FRAME_FOLDER})')
    parser.add_argument('--folders', nargs='+', default=None,
                        help='Only process these folders under video (default: all folders)')
    parser.add_argument('--force', action='store_true',
                        help='Re-extract videos even when the existing frames are valid')
    parser.add_argument('--workers', type=int, default=min(4, multiprocessing.cpu_count()),
                        help='Number of concurrent ffmpeg/ffprobe processes (default: 4 or CPU count)')
    parser.add_argument('--ffmpeg-bin', type=str, default='ffmpeg',
                        help='ffmpeg executable name or path')
    parser.add_argument('--ffprobe-bin', type=str, default='ffprobe',
                        help='ffprobe executable name or path')
    parser.add_argument('--probe-timeout', type=float, default=120.0,
                        help='ffprobe timeout per video in seconds (default: 120)')
    parser.add_argument('--encoder-time-base', choices=('default', 'filter'),
                        default='default',
                        help="'filter' for MSR-VTT, 'default' for all other "
                             'datasets (see ENCODER_TIME_BASE)')
    args = parser.parse_args()
    ENCODER_TIME_BASE = args.encoder_time_base

    if args.workers < 1:
        parser.error('--workers must be at least 1')
    if args.probe_timeout <= 0:
        parser.error('--probe-timeout must be positive')
    if shutil.which(args.ffmpeg_bin) is None:
        parser.error(f'ffmpeg executable not found: {args.ffmpeg_bin}')
    if shutil.which(args.ffprobe_bin) is None:
        parser.error(f'ffprobe executable not found: {args.ffprobe_bin}')

    dataset_path = os.path.abspath(args.dataset_path)
    video_root = (
        os.path.abspath(args.video_root)
        if args.video_root else os.path.join(dataset_path, VIDEO_FOLDER)
    )
    if not os.path.isdir(video_root):
        parser.error(f'video root not found: {video_root}')
    print(f'Scan videos in {video_root}/ ...', flush=True)
    print(f'Start extraction with {args.workers} workers.', flush=True)
    result_counts = {'processed': 0, 'skipped': 0, 'error': 0}
    with multiprocessing.Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(
                process_video_args,
                iter_video_args(
                    dataset_path,
                    args.frame_folder,
                    args.folders,
                    args.force,
                    args.ffmpeg_bin,
                    args.ffprobe_bin,
                    args.probe_timeout,
                    video_root,
                )):
            result_counts[result] += 1

    print(
        f"[SUMMARY] processed={result_counts['processed']}, "
        f"skipped={result_counts['skipped']}, errors={result_counts['error']}",
        flush=True,
    )
    if result_counts['error'] > 0:
        raise SystemExit(1)
