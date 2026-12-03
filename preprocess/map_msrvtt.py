"""Link the original MSR-VTT videos to the real-video names of GenVideo.

The released GenVideo test set names its 3-FPS real videos msrvtt_1 ...
msrvtt_10000. GenVideo-SN replaces them with the original MSR-VTT videos at
their native frame rates: msrvtt_N corresponds to video{N-1}.mp4 of MSR-VTT.

Usage:
    python preprocess/map_msrvtt.py \
        --msrvtt-videos datasets/downloads/MSRVTT/videos/all \
        --output datasets/MSRVTT/video/real_MSRVTT
"""

import argparse
import os

NUM_VIDEOS = 10000


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--msrvtt-videos', required=True,
                        help='folder videos/all of the extracted MSRVTT.zip')
    parser.add_argument('--output', required=True,
                        help='output folder of the renamed links')
    args = parser.parse_args()

    source_root = os.path.abspath(args.msrvtt_videos)
    os.makedirs(args.output, exist_ok=True)
    missing = []
    for index in range(1, NUM_VIDEOS + 1):
        source = os.path.join(source_root, f'video{index - 1}.mp4')
        target = os.path.join(args.output, f'msrvtt_{index}.mp4')
        if not os.path.isfile(source):
            missing.append(source)
            continue
        if os.path.lexists(target):
            if os.path.realpath(target) == os.path.realpath(source):
                continue
            raise FileExistsError(f'{target} exists and points elsewhere')
        os.symlink(source, target)
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} MSR-VTT videos are missing, e.g. {missing[0]}')
    print(f'Linked {NUM_VIDEOS} videos into {args.output}')


if __name__ == '__main__':
    main()
