"""Evaluate VTC: Tables II and III (accuracy), Table IV (efficiency), and
robustness to degradations on GenVideo-SN.

Accuracy. Every generated collection is evaluated with an equal number of real
videos. A video whose clip cannot be used (data/frames.py: a frame with an
aspect ratio above 6, or less than 8 pixels of content after black-border
removal) is never replaced by another video; it is listed in the log and in
scores.csv. If a collection has such videos, the first n usable real and the
first n usable generated videos, in manifest order, are evaluated, where n is
the smaller of the two numbers of usable videos. The script reports, per
collection and as the mean over collections:
  ACC   balanced accuracy at a threshold of 0.5, (TPR + 1 - FPR) / 2
  AP    average precision
  AUROC area under the ROC curve

Efficiency, at batch size 1:
  Params  number of model parameters
  GFLOPs  Prep.: preprocessing, counted as 7 operations per output value for
          resizing and 3 for normalization (8 x 224 x 224 x 3 values);
          Model: multiply-accumulate operations of the forward pass
          (torch.profiler FLOPs / 2)
  Time    Prep.: cropping and resizing on the CPU and normalization on the
          GPU; Model: forward pass; Total: preprocessing, host-to-device
          transfer, and forward pass. The selected frames of 5 generated and
          5 real videos per GenVideo-SN collection are first read into memory,
          so disk reads are excluded; the time per video is averaged over 5
          passes, and the fastest of 3 repeats is reported.

Usage:
    python test_vtc.py --checkpoint checkpoints/vtc.pth
"""

import argparse
import csv
import os
import time

import cv2

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from data.datasets import TestDataset
from data.frames import FRAME_SIZE, crop_and_resize, list_frames
from data.normalize import Normalizer
from data.sampling import CLIP_LEN, sample_clip
from models.vtc import VTC, load_checkpoint

# (name in the paper, manifest file)
GENVIDEO_SN = [
    ('Sora', 'Sora.csv'),
    ('MorphStudio', 'MorphStudio.csv'),
    ('Gen2', 'Gen2.csv'),
    ('HotShot', 'HotShot.csv'),
    ('Lavie', 'Lavie.csv'),
    ('Show_1', 'Show_1.csv'),
    ('MoonValley', 'MoonValley.csv'),
    ('Crafter', 'Crafter.csv'),
    ('ModelScope', 'ModelScope.csv'),
    ('WildScrape', 'WildScrape.csv'),
]
AI_ARTIST = [
    ('Seedance (Film)', 'seedance2.0.csv'),
    ('Seedance 2.0', 'seedance2.0_new.csv'),
    ('Kling 3.0', 'kling3.0.csv'),
    ('Runway Gen-4.5', 'Runway_ZHIYUAN.csv'),
    ('PixVerse V5.6', 'PixVerse.csv'),
    ('Hailuo 2.3', 'hailuo.csv'),
    ('Luma Ray3.14', 'Firefly_Luma.csv'),
    ('AI_artists', 'AI_artists.csv'),
]
# Gaussian blur (sigma), JPEG compression (quality), Gaussian noise (std/255).
DEGRADATIONS = [('blur', 1), ('blur', 2), ('blur', 3),
                ('jpeg', 90), ('jpeg', 70), ('jpeg', 50),
                ('noise', 10), ('noise', 30), ('noise', 50)]
METRICS = ('ACC', 'AP', 'AUROC')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--checkpoint', default='checkpoints/vtc.pth')
    parser.add_argument('--genvideo_sn_csv', default='datasets/GenVideo-Val/csv',
                        help='folder of the generated-video manifests')
    parser.add_argument('--real_csv', default='datasets/MSRVTT/csv/real_MSRVTT.csv',
                        help='manifest of the real test videos')
    parser.add_argument('--ai_artist_csv', default='datasets/AI-Artist/csv',
                        help='folder of the AI-Artist manifests')
    parser.add_argument('--frame_root', default='datasets',
                        help='root of relative frame folders in the manifests')
    parser.add_argument('--benchmarks', nargs='+',
                        default=['genvideo_sn', 'ai_artist', 'degradation'],
                        choices=['genvideo_sn', 'ai_artist', 'degradation'])
    parser.add_argument('--output', default='results/vtc')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    return parser


def cuda_time(function):
    """Result of `function` and its GPU time in ms."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = function()
    end.record()
    end.synchronize()
    return result, start.elapsed_time(end)


@torch.no_grad()
def predict(model, normalize, dataset, num_workers):
    """Score of every row of `dataset.df` (NaN for an unusable video) and the
    reason why a video is unusable ('' for a usable one)."""
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    scores = np.full(len(dataset), np.nan)
    reasons = [None] * len(dataset)
    for frames, label, index, reason in loader:
        index, reason = int(index), reason[0]
        if reasons[index] is not None or \
                int(label) != int(dataset.df['label'].iloc[index]):
            raise RuntimeError(f'Video {index} was read twice or mislabeled')
        reasons[index] = reason
        if not reason:
            frames = normalize(frames.cuda(non_blocking=True))
            scores[index] = torch.sigmoid(model(frames)).item()
    if any(r is None for r in reasons):
        raise RuntimeError('Some videos were not read')
    return scores, reasons


def balanced(labels, usable):
    """Mask of the evaluated videos: the first n usable real and the first n
    usable generated videos, in manifest order, where n is the smaller of the
    two numbers of usable videos."""
    real = np.flatnonzero(usable & (labels == 0))
    fake = np.flatnonzero(usable & (labels == 1))
    count = min(len(real), len(fake))
    used = np.zeros(len(labels), dtype=bool)
    used[real[:count]] = True
    used[fake[:count]] = True
    return used


def metrics(labels, scores):
    tpr = float(np.mean(scores[labels == 1] > 0.5))
    fpr = float(np.mean(scores[labels == 0] > 0.5))
    return {'ACC': (tpr + 1.0 - fpr) / 2.0,
            'AP': average_precision_score(labels, scores),
            'AUROC': roc_auc_score(labels, scores)}


def evaluate(args, model, normalize, title, collections, csv_root, log,
             writer, degradation=None):
    """Accuracy per collection; returns the test datasets and the means."""
    log(title)
    log(f'  {"Collection":<18}' + ''.join(f'{m:>8}' for m in METRICS)
        + f'{"Real":>7}{"Gen.":>7}')
    records, datasets, notes = [], [], []
    for name, file_name in collections:
        dataset = TestDataset(os.path.join(csv_root, file_name), args.real_csv,
                              args.frame_root, args.seed, degradation,
                              replace_unreadable=False)
        datasets.append(dataset)
        scores, reasons = predict(model, normalize, dataset, args.num_workers)
        df = dataset.df
        labels = df['label'].to_numpy().astype(int)
        used = balanced(labels, np.array([not r for r in reasons]))
        evaluated = df[used]
        if evaluated['video_id'].duplicated().any() or \
                evaluated['content_path'].duplicated().any():
            raise RuntimeError(f'{name}: duplicate test videos')
        counts = [int(np.sum(labels[used] == k)) for k in (0, 1)]
        if counts[0] != counts[1] or not counts[0]:
            raise RuntimeError(f'{name}: unbalanced test set {counts}')
        records.append(metrics(labels[used], scores[used]))
        for i, row in enumerate(df.itertuples()):
            status = (reasons[i] and f'unusable: {reasons[i]}') or \
                ('evaluated' if used[i] else 'not evaluated (balancing)')
            score = '' if np.isnan(scores[i]) else f'{scores[i]:.8f}'
            writer.writerow([title, name, row.video_id, row.content_path,
                             labels[i], score, int(used[i]), status])
            if reasons[i]:
                notes.append(f'    {name}: {row.video_id} '
                             f'({"generated" if labels[i] else "real"}), '
                             f'{reasons[i]}')
        log(f'  {name:<18}' + ''.join(
            f'{100 * records[-1][m]:8.2f}' for m in METRICS)
            + f'{counts[0]:7d}{counts[1]:7d}')
    mean = {m: np.mean([r[m] for r in records]) for m in METRICS}
    log(f'  {"Mean":<18}' + ''.join(f'{100 * mean[m]:8.2f}' for m in METRICS))
    if notes:
        log('  Unusable videos, not evaluated:')
        for note in notes:
            log(note)
    log('')
    return datasets, mean


def load_clips(datasets, per_collection=5):
    """Selected frames of `per_collection` generated and real videos of
    every test dataset, read into memory."""
    clips = []
    for dataset in datasets:
        half = len(dataset) // 2
        for index in list(range(per_collection)) + \
                list(range(half, half + per_collection)):
            row = dataset.df.iloc[index]
            names = list_frames(row['content_path'])
            images = [cv2.imread(os.path.join(row['content_path'], names[i]))
                      for i in sample_clip(row, train=False, seed=dataset.seed)]
            if crop_and_resize(images) is not None:
                clips.append(images)
    return clips


@torch.no_grad()
def efficiency(model, normalize, datasets, log, iterations=5, repeats=3,
               warmup=50):
    params = sum(p.numel() for p in model.parameters())
    sample = torch.randn(1, CLIP_LEN, 3, FRAME_SIZE, FRAME_SIZE, device='cuda')
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA],
            with_flops=True) as profiler:
        model(sample)
        torch.cuda.synchronize()
    model_gflops = sum(e.flops or 0 for e in profiler.key_averages()) / 2e9
    prep_gflops = 10 * CLIP_LEN * FRAME_SIZE * FRAME_SIZE * 3 / 1e9

    def run(images):
        start = time.perf_counter()
        packed = torch.from_numpy(np.stack(crop_and_resize(images))).pin_memory()
        cpu_ms = 1000.0 * (time.perf_counter() - start)
        frames, h2d_ms = cuda_time(lambda: packed.cuda(non_blocking=True))
        frames, gpu_ms = cuda_time(lambda: normalize(frames))
        _, model_ms = cuda_time(
            lambda: torch.sigmoid(model(frames.unsqueeze(0))))
        return cpu_ms + gpu_ms, h2d_ms, model_ms

    clips = load_clips(datasets)
    results = []
    for _ in range(repeats):
        for _ in range(warmup):
            model(sample)
        for _ in range(5):
            run(clips[0])
        torch.cuda.synchronize()
        times = np.mean([run(images) for _ in range(iterations)
                         for images in clips], axis=0)
        results.append((times.sum(), *times))
    total, prep, h2d, forward = min(results)
    log(f'Efficiency (batch size 1, {len(clips)} GenVideo-SN test videos)')
    log(f'  Params (M)   {params / 1e6:.3f}')
    log(f'  GFLOPs       Prep. {prep_gflops:.3f}   Model {model_gflops:.3f}   '
        f'Total {prep_gflops + model_gflops:.3f}')
    log(f'  Time (ms)    Prep. {prep:.3f}   Model {forward:.3f}   '
        f'Total {total:.3f}   (host-to-device {h2d:.3f})')


def main():
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    model = load_checkpoint(VTC(pretrained=False), args.checkpoint)
    model = model.cuda().eval()
    normalize = Normalizer('cuda')
    os.makedirs(args.output, exist_ok=True)

    with open(os.path.join(args.output, 'results.txt'), 'w') as result_file, \
            open(os.path.join(args.output, 'scores.csv'), 'w',
                 newline='') as score_file:
        def log(message):
            print(message, flush=True)
            result_file.write(message + '\n')

        writer = csv.writer(score_file)
        writer.writerow(['benchmark', 'collection', 'video_id', 'content_path',
                         'label', 'score', 'evaluated', 'status'])
        if 'genvideo_sn' in args.benchmarks:
            datasets, _ = evaluate(args, model, normalize, 'GenVideo-SN',
                                   GENVIDEO_SN, args.genvideo_sn_csv, log,
                                   writer)
            efficiency(model, normalize, datasets, log)
            log('')
        if 'ai_artist' in args.benchmarks:
            evaluate(args, model, normalize, 'AI-Artist', AI_ARTIST,
                     args.ai_artist_csv, log, writer)
        if 'degradation' in args.benchmarks:
            names = {'blur': 'Gaussian blur, sigma', 'jpeg': 'JPEG, quality',
                     'noise': 'Gaussian noise, std/255'}
            means = []
            for kind, level in DEGRADATIONS:
                _, mean = evaluate(
                    args, model, normalize,
                    f'GenVideo-SN, {names[kind]} {level}', GENVIDEO_SN,
                    args.genvideo_sn_csv, log, writer, (kind, level))
                means.append(mean)
            log(f'Degradations, mean over {len(means)} conditions' + ''.join(
                f'  {m} {100 * np.mean([x[m] for x in means]):.2f}'
                for m in METRICS))


if __name__ == '__main__':
    main()
