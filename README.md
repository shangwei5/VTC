# VTC: Visual Token Cycle for AI-Generated Video Detection

Official PyTorch implementation of **Beyond Similarity: Rethinking Temporal
Modeling for AI-Generated Video Detection**.

<p align="center">
  <a href="https://arxiv.org/abs/2612.05826"><img src="https://img.shields.io/badge/arXiv-2612.05826-b31b1b" alt="Paper on arXiv"></a>
  <a href="https://shangwei5.github.io/VTC-project-page/"><img src="https://img.shields.io/badge/Project-Page-green" alt="Project page"></a>
  <a href="https://huggingface.co/datasets/shangwei5/VTC-test-frames"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Test%20frames-yellow" alt="Test frames on Hugging Face"></a>
  <a href="checkpoints/vtc.pth"><img src="https://img.shields.io/badge/Model-vtc.pth-blue" alt="Trained model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey" alt="License: CC BY-NC 4.0"></a>
</p>

![Overview of VTC](assets/overview.png)

VTC detects AI-generated videos from how local visual tokens correspond across
frames. Eight frames of one shot pass through a shared MobileNetV3-Small and a
1×1 projection, giving 49 tokens per frame. For each frame pair, forward and
backward soft matches between the tokens give ten statistics of four
correspondence properties: round-trip return, transport entropy, match
similarity, and motion residual. Their mean and standard deviation over frame
pairs at strides 1, 2, and 4 form a 60-dimensional representation that a small
MLP classifies.

## Results

| | ACC | AP | AUROC |
|---|---:|---:|---:|
| GenVideo-SN (mean over 10 generators) | 85.03 | 94.82 | 94.46 |
| AI-Artist (mean over 8 collections) | 84.59 | 94.89 | 94.37 |

Under nine degradations of GenVideo-SN (Gaussian blur, JPEG compression, and
Gaussian noise at three strengths each), the mean AUROC is 95.28. VTC has
1.007M parameters and needs 0.487 GFLOPs per video.

<p align="center"><img src="assets/accuracy_time.png" width="420" alt="AUROC against time per video"></p>

## Repository layout

```text
├── test_vtc.py             # evaluation: accuracy, efficiency, robustness
├── train_vtc.py            # training
├── run_train_vtc.sh        # training launcher
├── prepare_data.sh         # download, extract, and decode all data
├── checkpoints/vtc.pth     # trained model
├── options/train_vtc.json  # training configuration
├── models/vtc.py           # network
├── data/
│   ├── sampling.py         # shot-consistent frame sampling
│   ├── frames.py           # frame reading, black-border removal, resizing
│   ├── normalize.py        # normalization on the GPU
│   └── datasets.py         # training and test datasets, augmentation
├── manifests/              # CSV manifests of all videos (gzip)
└── preprocess/             # frame decoding, manifests, shot detection
```

## Testing

### 1. Install

Python 3.10 or later and one CUDA GPU are required.

```bash
git clone https://github.com/shangwei5/VTC.git
cd VTC
pip install -r requirements.txt
```

### 2. Download the test frames

Download the decoded frames of all test videos (19.5 GB) from
**[VTC-test-frames on Hugging Face](https://huggingface.co/datasets/shangwei5/VTC-test-frames)**.
They contain the generated and the real videos of GenVideo-SN and the videos
of AI-Artist.

```bash
pip install -U huggingface_hub
hf download shangwei5/VTC-test-frames --repo-type dataset --local-dir datasets/downloads/test-frames
for part in GenVideo-SN_fake GenVideo-SN_real AI-Artist; do
  tar -xf datasets/downloads/test-frames/${part}.tar -C datasets
done
```

### 3. Install the manifests

```bash
for name in GenVideo-Val MSRVTT AI-Artist; do
  mkdir -p datasets/${name}/csv
  for f in manifests/${name}/*.csv.gz; do gunzip -c ${f} > datasets/${name}/csv/$(basename ${f} .gz); done
done
```

### 4. Run the evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python test_vtc.py --checkpoint checkpoints/vtc.pth
```

One run reports all results of the paper for VTC:

- **Accuracy** (Tables II and III): ACC (balanced accuracy at a threshold of
  0.5), AP, and AUROC in percent for every generated collection of
  GenVideo-SN and AI-Artist and for their mean. Each collection is evaluated
  with an equal number of real videos.
- **Efficiency** (Table IV): the number of parameters, the GFLOPs of
  preprocessing and of the forward pass (multiply-accumulate operations), and
  the time per video at batch size 1. The frames of 5 generated and 5 real
  videos per GenVideo-SN collection are first read into memory, so disk reads
  are excluded; the time is averaged over 5 passes, and the fastest of 3
  repeats is reported. Times depend on the hardware; the paper uses an NVIDIA
  RTX PRO 6000 GPU.
- **Robustness**: ACC, AP, and AUROC on GenVideo-SN under Gaussian blur
  (σ 1, 2, 3), JPEG compression (quality 90, 70, 50), and Gaussian noise
  (σ 10, 30, 50 on the 0–255 scale), and their mean over the nine conditions.
  Each frame is degraded after resizing, with a fixed seed per video.

**Evaluation subset.** One of the 380 AI-Artist videos is excluded during
preprocessing, and 48 generated videos of GenVideo-SN without a valid shot (at
least eight frames spanning at least 7/24 s) are excluded. For each generated collection, the first N eligible
generated videos in the manifest are paired with the first N real videos, where
N is the number of eligible generated videos, capped at 1,000. This gives 7,359
generated and 1,000 distinct real videos for GenVideo-SN and 379 videos for
AI-Artist; the released test frames contain exactly these videos. A video whose
clip cannot be used (a frame with an aspect ratio above 6, or less than 8 pixels
of content after black-border removal) is not evaluated and is never replaced
by another video; such videos are listed in the log. A collection with such
videos is evaluated on its first n usable real and first n usable generated
videos, where n is the smaller of the two numbers. On GenVideo-SN, 16 videos
cannot be used (one real video and 15 of WildScrape); the real video is shared
by Crafter, Gen2 and Lavie, so one further generated video of each of these
collections is left out to keep them balanced. This gives 7,341 generated and
999 distinct real videos for evaluation; AI-Artist is unaffected.

The results are written to `results/vtc/results.txt`, and the score of every
video to `results/vtc/scores.csv`. Use `--benchmarks` (any of `genvideo_sn`,
`ai_artist`, `degradation`) to run only some of them.

## Training

### 5. Prepare the data from the original videos

Training needs the training set, which is decoded from the original videos.
`prepare_data.sh` downloads the videos, extracts them, decodes every frame at
the native frame rate, installs the manifests, and checks that the number of
decoded frames of every video equals the manifest.

```bash
pip install modelscope gdown          # also requires ffmpeg, wget, and unzip
bash prepare_data.sh genvideo_100k genvideo_val
```

Data are written to `datasets/` (set `DATA_ROOT` to change it; `WORKERS` sets
the number of parallel decoders). The script can also prepare the test data
from the original videos (parts `msrvtt` and `ai_artist`); the test frames of
step 2 are those used in the paper.

| Part | Content | Source |
|---|---|---|
| `genvideo_100k` | training set GenVideo-100K: real videos from Youku-mPLUG and generated videos of ten generators (DynamiCrafter, I2VGen-XL, Latte, OpenSora, Pika, SD, SEINE, SVD, VideoCrafter, ZeroScope); about 230 GB | https://modelscope.cn/datasets/cccnju/GenVideo-100K |
| `genvideo_val` | GenVideo test set: generated test videos of ten generators, and 3-FPS MSR-VTT real videos used for validation during training | https://modelscope.cn/datasets/cccnju/Gen-Video/resolve/master/GenVideo-Val.zip |
| `msrvtt` | original MSR-VTT videos at native frame rates, the real test videos of GenVideo-SN | https://www.robots.ox.ac.uk/~maxbain/frozen-in-time/data/MSRVTT.zip |
| `ai_artist` | AI-Artist [(Shang et al., NeurIPS 2026)](https://arxiv.org/abs/2610.35148), eight collections of recent generators | https://drive.google.com/file/d/1l7d_qC9mtnEy5PgSPspKbRVDkkMMHS-h/view?usp=sharing |

GenVideo-SN consists of the generated test videos of `genvideo_val` and the
real videos of `msrvtt`. The real video `msrvtt_N` of GenVideo corresponds to
`video{N-1}.mp4` of MSR-VTT; `preprocess/map_msrvtt.py` creates this mapping.

After preparation, the data are organized as follows:

```text
datasets/
├── GenVideo-100K/
│   ├── video/{Real, I2VGEN_XL, train_DynamicCrafter, ...}/*.mp4
│   ├── frames/<collection>/<video_id>/{1,2,...}.jpg
│   └── csv/<collection>.csv
├── GenVideo-Val/
│   ├── video/{Crafter, Gen2, ..., WildScrape, real_MSRVTT}/*.mp4
│   ├── frames/<collection>/<video_id>/
│   └── csv/<collection>.csv
├── MSRVTT/
│   ├── video/real_MSRVTT/msrvtt_{1..10000}.mp4
│   ├── frames/real_MSRVTT/<video_id>/
│   └── csv/real_MSRVTT.csv
├── AI-Artist/
│   ├── video/{seedance2.0, kling3.0, ..., AI_artists}/*
│   ├── frames/<collection>/<video_id>/
│   └── csv/<collection>.csv
└── downloads/                         # original archives
```

### 6. Train

```bash
bash run_train_vtc.sh 0                       # GPU 0, options/train_vtc.json
bash run_train_vtc.sh 0 path/to/config.json   # another configuration
```

Training runs for 55K iterations on one GPU with batch size 32, Adam without
weight decay, gradient clipping at 1, and binary cross-entropy:

| Iterations | Trainable parameters | Learning rate | Cosine period |
|---|---|---|---|
| 1–5K | last backbone stage | 1e-4 | 60K |
| | projector and classifier | 1e-3 | |
| 5K–55K | early backbone layers | 1e-4 | 100K |
| | all other parameters | 3e-4 | |

During the first 5K iterations, the early backbone layers are frozen and their
BatchNorm statistics are fixed. At iteration 5K the whole network is unfrozen
and a new Adam optimizer is created. Each phase follows its own cosine schedule
towards a minimum learning rate of 1e-5; the cosine period of a phase is longer
than the phase itself. Augmentation applies random horizontal and vertical
flips and, with probability 0.5, one of JPEG compression (quality 50–95),
Gaussian blur (σ 0.1–3.0), or Gaussian noise (σ 5–50) with the same strength
to all frames of a clip.

Checkpoints are saved every 5K iterations to
`experiments/vtc/models/<iteration>.pth`, and validation ACC, AP, and AUROC
are written to `experiments/vtc/train.log`. The model reported in the paper
corresponds to `55000.pth`. Training resumes automatically from the latest
checkpoint.

## Manifests

The manifests in `manifests/` record, for every video, its frame folder
relative to `datasets/`, its frame timestamps, and its shots. With them, shot
selection and frame sampling are identical to the paper. Each row describes
one video:

| Column | Content |
|---|---|
| `video_id` | video name |
| `content_path` | frame folder, relative to `datasets/` |
| `label` | 0 for real, 1 for generated |
| `frame_len` | number of frames |
| `frame_timestamps` | JSON list of frame times in seconds |
| `timestamp_valid` | whether the timestamps are complete and strictly increasing |
| `shot_schema_version` | 1 |
| `shot_metadata_valid` | whether shot detection succeeded |
| `shot_sampling_valid` | whether at least one shot is valid for sampling |
| `shot_segments` | JSON list of `[start_index, end_index, start_time, end_time]` for all shots |
| `valid_shot_segments` | the shots with at least 8 frames that span at least 7/24 s |

During training, one valid shot is drawn with probability proportional to its
duration and eight distinct frames are sampled uniformly in time across it.
During validation and testing, the shot and frames of each video are fixed by
a seed.

Frames are decoded with FFmpeg 6.1.1. FFmpeg's default JPEG compression
depends on the time base of the encoder, so `decode_frames.py` uses
`--encoder-time-base filter` for MSR-VTT and the default for all other
datasets, as `prepare_data.sh` does. The manifests can also be rebuilt from
the decoded frames:

```bash
python preprocess/build_manifest.py --dataset-path datasets/GenVideo-Val \
    --is-real False --folders Crafter Gen2 HotShot Lavie ModelScope MoonValley \
    MorphStudio Show_1 Sora WildScrape
python preprocess/detect_shots.py --dataset-path datasets/GenVideo-Val
```

`build_manifest.py` reads the frame timestamps written during decoding and
writes `csv_raw/<collection>.csv`; `detect_shots.py` detects scene cuts with
the FFmpeg scene score at a threshold of 0.35 and writes `csv/<collection>.csv`.

## Citation

If you use this code, the trained model, or GenVideo-SN, please cite our paper:

```bibtex
@article{shang2026vtc,
  author  = {Shang, Wei and Li, Zhiyuan and Huang, Jincheng and Zhu, Dongliang and He, Shengfeng},
  title   = {Beyond Similarity: Rethinking Temporal Modeling for {AI}-Generated Video Detection},
  journal = {arXiv preprint arXiv:2612.05826},
  year    = {2026}
}
```

Please also cite the datasets you use:

**GenVideo (training set and generated test videos)**

```bibtex
@article{demamba,
  author  = {Chen, Haoxing and Hong, Yan and Huang, Zizheng and Xu, Zhuoer and Gu, Zhangxuan and Li, Yaohui and Lan, Jun and Zhu, Huijia and Zhang, Jianfu and Wang, Weiqiang and others},
  title   = {{DeMamba}: {AI}-Generated Video Detection on Million-Scale {GenVideo} Benchmark},
  journal = {Science China Information Sciences},
  volume  = {69},
  number  = {6},
  pages   = {162103},
  year    = {2026}
}
```

**Youku-mPLUG (real training videos)**

```bibtex
@article{youku,
  author  = {Xu, Haiyang and Ye, Qinghao and Wu, Xuan and Yan, Ming and Miao, Yuan and Ye, Jiabo and Xu, Guohai and Hu, Anwen and Shi, Yaya and Xu, Guangwei and others},
  title   = {Youku-{mPLUG}: A 10 Million Large-Scale {Chinese} Video-Language Dataset for Pre-Training and Benchmarks},
  journal = {arXiv preprint arXiv:2306.04362},
  year    = {2023}
}
```

**MSR-VTT (real test videos)**

```bibtex
@inproceedings{msrvtt,
  author    = {Xu, Jun and Mei, Tao and Yao, Ting and Rui, Yong},
  title     = {{MSR-VTT}: A Large Video Description Dataset for Bridging Video and Language},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  pages     = {5288--5296},
  year      = {2016}
}
```

**AI-Artist**

```bibtex
@inproceedings{tsdnet,
  author    = {Shang, Wei and Li, Zhiyuan and He, Shengfeng},
  title     = {Temporal Slice Learning for {AI}-Generated Video Detection with 400$\times$ Fewer {FLOPs}},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

The code and the trained model are released under the
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license for
non-commercial research only; see [LICENSE](LICENSE). The datasets keep the
licenses of their sources, and the decoded test frames on HuggingFace are
released under CC BY-NC-SA 4.0.
