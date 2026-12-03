"""Check decoded frames against the released manifests.

For every manifest row, the number of frames in its folder must equal
`frame_len`; then shot selection and frame sampling match the paper exactly.

Usage:
    python preprocess/check_frames.py --frame-root datasets \
        --manifests datasets/*/csv/*.csv
"""

import argparse
import csv
import glob
import os
import sys

FRAME_EXTS = ('.png', '.jpg', '.jpeg')


def count_frames(folder):
    if not os.path.isdir(folder):
        return None
    return sum(1 for name in os.listdir(folder)
               if os.path.splitext(name)[1].lower() in FRAME_EXTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--frame-root', default='datasets')
    parser.add_argument('--manifests', nargs='+',
                        default=sorted(glob.glob('datasets/*/csv/*.csv')))
    args = parser.parse_args()
    csv.field_size_limit(sys.maxsize)

    all_ok = True
    for manifest in args.manifests:
        missing = mismatched = 0
        examples = []
        with open(manifest, newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            path = row['content_path']
            folder = path if os.path.isabs(path) else os.path.join(
                args.frame_root, path)
            count = count_frames(folder)
            if count is None:
                missing += 1
                examples.append(f'missing {folder}')
            elif count != int(row['frame_len']):
                mismatched += 1
                examples.append(
                    f'{folder}: {count} frames, manifest {row["frame_len"]}')
        ok = missing == 0 and mismatched == 0
        all_ok &= ok
        print(f'[{"OK" if ok else "FAIL"}] {manifest}: {len(rows)} videos, '
              f'{missing} missing, {mismatched} with a different frame count')
        for line in examples[:3]:
            print('    ' + line)
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
