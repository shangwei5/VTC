"""Detect shot boundaries and add them to the CSV manifests.

Scene cuts are detected with the FFmpeg scene score (threshold 0.35). A shot
is valid for sampling when it has at least 8 frames and spans at least
7/24 s.

Input:  <dataset>/csv_raw/<collection>.csv
Output: <dataset>/csv/<collection>.csv
"""

import os
import re
import json
import math
import shutil
import bisect
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd


DEFAULT_INPUT_FOLDER = 'csv_raw'
DEFAULT_OUTPUT_FOLDER = 'csv'
VIDEO_FOLDER = 'video'
VIDEO_EXTS = (
    '.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v',
    '.mpeg', '.mpg', '.wmv', '.flv', '.gif',
)
PTS_PATTERN = re.compile(r'\bpts_time:\s*([-+0-9.eE]+)')


def value_is_true(value):
    return str(value).strip().lower() == 'true'


def parse_frame_timestamps(value):
    if isinstance(value, (list, tuple)):
        timestamps = list(value)
    else:
        timestamps = json.loads(str(value))
    timestamps = [float(timestamp) for timestamp in timestamps]
    if len(timestamps) < 2:
        raise ValueError('fewer than two frame timestamps')
    if not all(math.isfinite(timestamp) for timestamp in timestamps):
        raise ValueError('frame timestamps contain non-finite values')
    if not all(
            timestamps[index + 1] > timestamps[index]
            for index in range(len(timestamps) - 1)):
        raise ValueError('frame timestamps are not strictly increasing')
    return timestamps


def find_source_video(row, dataset_path, video_root=None):
    video_path = str(row.get('video_path') or '').strip()
    if video_path and video_path.lower() != 'nan' and os.path.isfile(video_path):
        return os.path.abspath(video_path)

    dataset = str(row.get('dataset') or '').strip()
    video_id = str(row.get('video_id') or '').strip()
    if not dataset or not video_id:
        return None

    if video_root is None:
        video_root = os.path.join(dataset_path, VIDEO_FOLDER)
    source_stem = os.path.join(video_root, dataset, video_id)
    if os.path.isfile(source_stem):
        return os.path.abspath(source_stem)

    parent = os.path.dirname(source_stem)
    stem = os.path.basename(source_stem)
    if not os.path.isdir(parent):
        return None

    candidates = []
    for entry in os.scandir(parent):
        entry_stem, extension = os.path.splitext(entry.name)
        if entry.is_file() and entry_stem == stem and extension.lower() in VIDEO_EXTS:
            candidates.append(entry.path)
    return os.path.abspath(sorted(candidates)[0]) if candidates else None


def compact_ffmpeg_error(stderr):
    lines = [line.strip() for line in str(stderr).splitlines() if line.strip()]
    useful = [
        line for line in lines
        if ('error' in line.lower() or 'invalid' in line.lower()
            or 'failed' in line.lower() or 'conversion' in line.lower())
    ]
    selected = useful[-3:] if useful else lines[-3:]
    return ' | '.join(selected)[:1000]


def detect_scene_timestamps(video_path, ffmpeg_bin, scene_threshold,
                            analysis_width, timeout):
    threshold = format(float(scene_threshold), '.12g')
    filter_graph = (
        f'scale={int(analysis_width)}:-2:flags=fast_bilinear,'
        f'select=eq(n\\,0)+gt(scene\\,{threshold}),showinfo'
    )
    command = [
        ffmpeg_bin,
        '-hide_banner',
        '-nostdin',
        '-nostats',
        '-loglevel', 'info',
        '-threads', '1',
        '-i', video_path,
        '-map', '0:v:0',
        '-an', '-sn', '-dn',
        '-vf', filter_graph,
        '-f', 'null',
        '-',
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode != 0:
        detail = compact_ffmpeg_error(completed.stderr)
        raise RuntimeError(
            f'ffmpeg exited with code {completed.returncode}: {detail}'
        )

    selected_timestamps = []
    for line in completed.stderr.splitlines():
        if 'showinfo' not in line or 'pts_time:' not in line:
            continue
        match = PTS_PATTERN.search(line)
        if match is not None:
            selected_timestamps.append(float(match.group(1)))
    if not selected_timestamps:
        raise RuntimeError('ffmpeg scene detector returned no first-frame timestamp')

    first_timestamp = selected_timestamps[0]
    return first_timestamp, selected_timestamps[1:]


def map_scene_cuts(frame_timestamps, detector_first_timestamp,
                   detector_cut_timestamps):
    first_timestamp = frame_timestamps[0]
    cut_indices = []
    for cut_timestamp in detector_cut_timestamps:
        aligned_timestamp = first_timestamp + (
            float(cut_timestamp) - float(detector_first_timestamp)
        )
        index = bisect.bisect_left(frame_timestamps, aligned_timestamp - 1e-6)
        if 0 < index < len(frame_timestamps):
            cut_indices.append(index)
    return sorted(set(cut_indices))


def build_shot_segments(frame_timestamps, cut_indices, min_shot_frames,
                        min_shot_duration):
    frame_count = len(frame_timestamps)
    starts = [0] + list(cut_indices)
    ends = [index - 1 for index in cut_indices] + [frame_count - 1]
    segments = []
    valid_segments = []

    for start_index, end_index in zip(starts, ends):
        if end_index < start_index:
            continue
        segment = [
            int(start_index),
            int(end_index),
            float(frame_timestamps[start_index]),
            float(frame_timestamps[end_index]),
        ]
        segments.append(segment)
        frame_len = end_index - start_index + 1
        duration = frame_timestamps[end_index] - frame_timestamps[start_index]
        if (frame_len >= min_shot_frames
                and duration + 1e-9 >= min_shot_duration):
            valid_segments.append(segment)
    return segments, valid_segments


def empty_shot_metadata(error, scene_threshold, analysis_width,
                        min_shot_frames, min_shot_duration):
    return {
        'shot_schema_version': 1,
        'scene_detector': 'ffmpeg_scene',
        'shot_video_path': '',
        'scene_threshold': scene_threshold,
        'scene_analysis_width': analysis_width,
        'min_shot_frames': min_shot_frames,
        'min_shot_duration': min_shot_duration,
        'scene_cut_count': 0,
        'scene_cut_indices': '[]',
        'scene_cut_timestamps': '[]',
        'shot_count': 0,
        'valid_shot_count': 0,
        'shot_segments': '[]',
        'valid_shot_segments': '[]',
        'longest_shot_frame_len': 0,
        'longest_shot_duration': 0.0,
        'shot_metadata_valid': False,
        'shot_sampling_valid': False,
        'shot_metadata_error': str(error)[:1000],
    }


def process_row(row, dataset_path, video_root, ffmpeg_bin, scene_threshold,
                analysis_width, min_shot_frames, min_shot_duration, timeout):
    metadata = empty_shot_metadata(
        '', scene_threshold, analysis_width,
        min_shot_frames, min_shot_duration
    )
    try:
        if not value_is_true(row.get('timestamp_valid', False)):
            raise ValueError('timestamp_valid is false')
        frame_timestamps = parse_frame_timestamps(row.get('frame_timestamps'))
        frame_len = int(row.get('frame_len'))
        if len(frame_timestamps) != frame_len:
            raise ValueError(
                f'frame/timestamp mismatch: frames={frame_len}, '
                f'timestamps={len(frame_timestamps)}'
            )

        video_path = find_source_video(row, dataset_path, video_root)
        if video_path is None:
            raise FileNotFoundError('source video not found')

        detector_first, detector_cuts = detect_scene_timestamps(
            video_path, ffmpeg_bin, scene_threshold, analysis_width, timeout
        )
        cut_indices = map_scene_cuts(
            frame_timestamps, detector_first, detector_cuts
        )
        segments, valid_segments = build_shot_segments(
            frame_timestamps, cut_indices, min_shot_frames, min_shot_duration
        )
        if not segments:
            raise RuntimeError('scene detector produced no shot segments')

        longest_segment = max(
            segments,
            key=lambda segment: (
                segment[1] - segment[0] + 1,
                segment[3] - segment[2],
            ),
        )
        metadata.update({
            'shot_video_path': video_path,
            'scene_cut_count': len(cut_indices),
            'scene_cut_indices': json.dumps(cut_indices, separators=(',', ':')),
            'scene_cut_timestamps': json.dumps(
                [frame_timestamps[index] for index in cut_indices],
                separators=(',', ':'),
            ),
            'shot_count': len(segments),
            'valid_shot_count': len(valid_segments),
            'shot_segments': json.dumps(segments, separators=(',', ':')),
            'valid_shot_segments': json.dumps(
                valid_segments, separators=(',', ':')
            ),
            'longest_shot_frame_len': (
                longest_segment[1] - longest_segment[0] + 1
            ),
            'longest_shot_duration': (
                longest_segment[3] - longest_segment[2]
            ),
            'shot_metadata_valid': True,
            'shot_sampling_valid': bool(valid_segments),
            'shot_metadata_error': (
                '' if valid_segments else
                f'no shot contains at least {min_shot_frames} unique frames '
                f'over {min_shot_duration:.6f} seconds'
            ),
        })
    except Exception as error:
        metadata['shot_metadata_error'] = f'{type(error).__name__}: {error}'[:1000]
    return metadata


def list_csv_paths(input_root, folders):
    if folders:
        paths = [os.path.join(input_root, folder + '.csv') for folder in folders]
    else:
        paths = [
            entry.path for entry in os.scandir(input_root)
            if entry.is_file() and entry.name.lower().endswith('.csv')
        ]
    return sorted(paths)


def main(dataset_path, folders=None, input_folder=DEFAULT_INPUT_FOLDER,
         output_folder=DEFAULT_OUTPUT_FOLDER, scene_threshold=0.35,
         analysis_width=160, min_shot_frames=8,
         min_shot_duration=7.0 / 24.0, workers=4,
         ffmpeg_bin='ffmpeg', timeout=300.0, video_root=None):
    dataset_path = os.path.abspath(dataset_path)
    video_root = os.path.abspath(video_root) if video_root else None
    input_root = os.path.join(dataset_path, input_folder)
    output_root = os.path.join(dataset_path, output_folder)

    if not os.path.isdir(input_root):
        raise FileNotFoundError(f'Input CSV folder not found: {input_root}')
    if video_root is not None and not os.path.isdir(video_root):
        raise FileNotFoundError(f'Video root not found: {video_root}')
    if os.path.abspath(input_root) == os.path.abspath(output_root):
        raise ValueError('Input and output CSV folders must be different')
    if not 0.0 < scene_threshold < 1.0:
        raise ValueError('scene_threshold must be between 0 and 1')
    if analysis_width < 32:
        raise ValueError('analysis_width must be at least 32')
    if min_shot_frames < 2:
        raise ValueError('min_shot_frames must be at least 2')
    if min_shot_duration <= 0:
        raise ValueError('min_shot_duration must be positive')
    if workers < 1:
        raise ValueError('workers must be at least 1')
    if shutil.which(ffmpeg_bin) is None:
        raise FileNotFoundError(f'ffmpeg executable not found: {ffmpeg_bin}')

    csv_paths = list_csv_paths(input_root, folders)
    if not csv_paths:
        raise FileNotFoundError(f'No CSV files found in: {input_root}')
    missing = [path for path in csv_paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError('CSV files not found:\n  ' + '\n  '.join(missing))

    os.makedirs(output_root, exist_ok=True)
    for input_path in csv_paths:
        data = pd.read_csv(input_path)
        required = {
            'dataset', 'video_id', 'video_path', 'frame_len',
            'frame_timestamps', 'timestamp_valid',
        }
        missing_columns = sorted(required.difference(data.columns))
        if missing_columns:
            raise ValueError(
                f'{input_path}: missing required columns {missing_columns}'
            )

        rows = data.to_dict(orient='records')
        name = os.path.splitext(os.path.basename(input_path))[0]
        print(
            f'[START] {name}: detect shots for {len(rows)} videos '
            f'with {workers} workers',
            flush=True,
        )

        def process(row):
            return process_row(
                row, dataset_path, video_root, ffmpeg_bin, scene_threshold,
                analysis_width, min_shot_frames, min_shot_duration, timeout,
            )

        metadata_rows = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, metadata in enumerate(executor.map(process, rows), start=1):
                metadata_rows.append(metadata)
                if index % 100 == 0 or index == len(rows):
                    print(f'[PROGRESS] {name}: {index}/{len(rows)}', flush=True)

        metadata_frame = pd.DataFrame(metadata_rows, index=data.index)
        duplicate_columns = [
            column for column in metadata_frame.columns if column in data.columns
        ]
        if duplicate_columns:
            data = data.drop(columns=duplicate_columns)
        output = pd.concat([data, metadata_frame], axis=1)

        output_path = os.path.join(output_root, os.path.basename(input_path))
        temporary_path = output_path + '.tmp'
        output.to_csv(temporary_path, encoding='utf-8', index=False)
        os.replace(temporary_path, output_path)

        detected = int(output['shot_metadata_valid'].map(value_is_true).sum())
        sampling_valid = int(output['shot_sampling_valid'].map(value_is_true).sum())
        cut_count = int(output['scene_cut_count'].sum())
        print(
            f'[DONE] {name}: {len(output)} rows -> {output_path} | '
            f'detected={detected}/{len(output)}, '
            f'sampling-valid={sampling_valid}/{len(output)}, '
            f'cuts={cut_count}',
            flush=True,
        )

        failures = output[~output['shot_sampling_valid'].map(value_is_true)]
        if len(failures):
            print(
                f'[WARN] {name}: {len(failures)} rows cannot be used by '
                f'shot-aware sampling',
                flush=True,
            )
            for _, row in failures.head(10).iterrows():
                print(
                    f"       {row['video_id']}: {row['shot_metadata_error']}",
                    flush=True,
                )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Append FFmpeg scene boundaries to CSV manifests.'
    )
    parser.add_argument('--dataset-path', required=True,
                        help='Dataset root containing video and csv_raw')
    parser.add_argument('--video-root', default=None,
                        help='Optional relocated video folder containing dataset subfolders')
    parser.add_argument('--folders', nargs='+', default=None,
                        help='Optional CSV stems. Omit to process every CSV file.')
    parser.add_argument('--input-folder', default=DEFAULT_INPUT_FOLDER,
                        help=f'Input CSV folder (default: {DEFAULT_INPUT_FOLDER})')
    parser.add_argument('--output-folder', default=DEFAULT_OUTPUT_FOLDER,
                        help=f'Output CSV folder (default: {DEFAULT_OUTPUT_FOLDER})')
    parser.add_argument('--scene-threshold', type=float, default=0.35,
                        help='FFmpeg scene score threshold (default: 0.35)')
    parser.add_argument('--analysis-width', type=int, default=160,
                        help='Detection resize width used only for scene scoring')
    parser.add_argument('--min-shot-frames', type=int, default=8,
                        help='Minimum unique extracted frames in a usable shot')
    parser.add_argument('--min-shot-duration', type=float, default=7.0 / 24.0,
                        help='Minimum timestamp span in a usable shot')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of concurrent FFmpeg processes')
    parser.add_argument('--ffmpeg-bin', default='ffmpeg',
                        help='FFmpeg executable name or path')
    parser.add_argument('--timeout', type=float, default=300.0,
                        help='FFmpeg timeout per video in seconds')
    args = parser.parse_args()

    main(
        args.dataset_path,
        args.folders,
        args.input_folder,
        args.output_folder,
        args.scene_threshold,
        args.analysis_width,
        args.min_shot_frames,
        args.min_shot_duration,
        args.workers,
        args.ffmpeg_bin,
        args.timeout,
        args.video_root,
    )
