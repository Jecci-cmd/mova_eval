<p align="center">
    <img src="./assets/logo.png" width="400"/>
</p>

<div align="center">
    <a href="https://github.com/OpenMOSS/MOVA"><img src="https://img.shields.io/badge/Github-Star-yellow?logo=Github&amp"></a>
    <a href="https://huggingface.co/collections/OpenMOSS-Team/mova"><img src="https://img.shields.io/badge/Huggingface-Download-orange?logo=Huggingface&amp"></a>
    <a href="https://mosi.cn/models/mova"><img src="https://img.shields.io/badge/Website-View-blue?logo=Website&amp"></a>
    <a href="https://studio.mosi.cn/docs/models/mova?src=github"><img src="https://img.shields.io/badge/API-Apply-green?logo=OpenAI&amp"></a>
    <a href="https://arxiv.org/abs/2602.08794">
      <img src="https://img.shields.io/badge/Arxiv-2602.08794-red?logo=Arxiv&amp">
    </a>
</div>
<div align="center">
    <a href="https://discord.gg/J2BBgVMRVZ"><img src="https://img.shields.io/badge/Discord-Join-blueviolet?logo=discord&amp"></a>
    <a href="https://x.com/Open_MOSS"><img src="https://img.shields.io/badge/X-Follow-blue?logo=x&amp"></a>
    <a href="https://gist.github.com/user-attachments/assets/abf31f41-55d3-4e4e-9f25-966bf6d23fc1"><img src="https://img.shields.io/badge/Wechat-Join-green?logo=wechat&amp"></a>
</div>

# MOVA Eval

Evaluation toolkit for **MOVA** (**MO**SS **V**ideo and **A**udio), providing a comprehensive suite of metrics for assessing synchronized audio-visual video generation quality.

## 🎬 Demo

<div align="center">
  <video src="https://gist.github.com/user-attachments/assets/cee573cc-56ce-4987-beef-0b374e1ed3b7" width="70%" poster=""> </video>
</div>

Single person speech:
<details>
  <summary>Click to expand</summary>
  <video src="https://gist.github.com/user-attachments/assets/118a6597-054b-4bb9-812a-c225e93f12f7" width="70%"></video>
</details>

Multi-person speech:
<details>
  <summary>Click to expand</summary>
  <video src="https://gist.github.com/user-attachments/assets/a11b1d1e-b0da-4c45-9aeb-c74a64131b6d" width="70%"></video>
</details>

View more demos on our [website](https://mosi.cn/models/mova).

## Metrics Overview

| # | Metric | Script | What it measures | Higher/Lower is better |
|---|--------|--------|------------------|----------------------|
| 1 | **Audio Amplitude & Loudness** | `metrics/audio_amplitude/eval_audio_amplitude.py` | RMS amplitude, LUFS loudness | Context-dependent |
| 2 | **DNSMOS (P808 MOS)** | `metrics/dnsmos/eval_dnsmos.py` | Audio speech quality (no-reference) | Higher |
| 3 | **DeSync** | `metrics/av_quality/eval_av_quality.py` | Audio-video synchronization offset (Synchformer) | Lower |
| 4 | **IB-Score** | `metrics/av_quality/eval_av_quality.py` | Audio-visual semantic alignment (ImageBind cosine sim) | Higher |
| 5 | **AV-Align** | `metrics/av_quality/eval_av_quality.py` | Audio-onset / optical-flow alignment (IoU) | Higher |
| 6 | **VideoReward** | `metrics/video_reward/eval_video_reward.py` | Visual Quality (VQ), Motion Quality (MQ), Text Alignment (TA), Video Reward Overall | Higher |
| 7 | **IS (Inception Score)** | `metrics/audio_is_clap/eval_audio_is_clap.py` | Audio diversity/quality (PANNs Cnn14) | Higher |
| 8 | **CLAP Score** | `metrics/audio_is_clap/eval_audio_is_clap.py` | Audio-text alignment (cosine similarity) | Higher |
| 9 | **LSE-D** | `models/wav2lip/evaluation/syncnet_python/eval_lip_sync.py` | Lip sync error distance (SyncNet) | Lower |
| 10 | **LSE-C** | `models/wav2lip/evaluation/syncnet_python/eval_lip_sync.py` | Lip sync error confidence (SyncNet) | Higher |

## Reproducibility Verification

We evaluate **MOVA-360p** (s_B=1.0, step 105000) on the [Verse-Bench](https://huggingface.co/datasets/dorni/Verse-Bench) benchmark and compare this toolkit's scores against the MOVA technical report ([arXiv:2602.08794](https://arxiv.org/abs/2602.08794), Table 4).

To reproduce these results, ensure your input directory contains only the `step_105000` subdirectory (i.e., organize your videos so that `--input_dir` points to a directory with a single `step_105000/` subfolder containing category directories).

| Metric | Direction | Paper Score | mova_eval Score | Relative Error | Evaluated On |
|--------|-----------|-------------|-----------------|---------------|-------------|
| IS | ↑ | 4.269 | 4.344 | +1.8% | Verse-Bench (set1+2+3) |
| DNSMOS | ↑ | 3.797 | 3.848 | +1.3% | set3 (speech) |
| DeSync | ↓ | 0.475 | 0.474 | -0.3% | Verse-Bench (set1+2+3) |
| IB-Score | ↑ | 0.286 | 0.288 | +0.5% | Verse-Bench (set1+2+3) |
| LSE-D | ↓ | 8.098 | 8.201 | +1.3% | set3 (speech) |
| LSE-C | ↑ | 6.278 | 5.594 | -10.9% | set3 (speech) |

**Notes:**
- Verse-Bench consists of set1 (205 videos), set2 (295 videos), and set3 (100 videos), totaling 600 items. When running with a Verse-Bench-only prompt JSON (containing only set1/set2/set3 categories), the `all` key in the output JSON equals the mean of per-category means for these three categories.
- IS, DeSync, and IB-Score are aggregated as the mean of per-category means across set1, set2, and set3.
- DNSMOS (a speech quality metric) is evaluated on set3 only, which contains exclusively speech videos.
- LSE-D and LSE-C (lip sync metrics) are evaluated on set3 only, on the subset where face detection succeeds. Due to minor differences in video decoding across environments, the set of videos with detected faces may vary slightly across runs, causing LSE-C to fluctuate more than other metrics.
- Small differences between mova_eval and paper scores (<2% relative error for 5 of 6 metrics) are expected due to minor variations in model checkpoints and inference configurations.
- cpCER (0.177) is reported in the paper but not currently included in this toolkit (it requires a dedicated ASR pipeline).

## Directory Structure

```
mova_eval/
├── scripts/
│   ├── run_eval.sh              # Main evaluation pipeline
│   ├── setup_envs.sh            # Create conda environments
│   ├── set_env.sh               # Set Python interpreter paths
│   ├── convert_prompts.py       # Convert prompt formats to prompts.json
│   └── download_weights.sh      # Download pretrained model weights
├── envs/
│   ├── requirements_visual.txt  # VideoReward dependencies
│   ├── requirements_av.txt      # AV Quality + Lip Sync dependencies
│   ├── requirements_audio.txt   # Audio IS + CLAP dependencies
│   └── requirements_dnsmos.txt  # DNSMOS + Audio Amplitude dependencies
├── metrics/
│   ├── video_reward/            # VideoReward (VQ/MQ/TA/Video Reward Overall)
│   ├── av_quality/              # DeSync, IB-Score, AV-Align
│   ├── audio_is_clap/           # IS + CLAP Score
│   ├── dnsmos/                  # DNSMOS P808 MOS
│   └── audio_amplitude/         # RMS Amplitude + LUFS Loudness
├── models/
│   ├── wav2lip/                 # Wav2Lip + SyncNet (lip sync eval)
│   ├── pytorchvideo/            # PyTorchVideo (video backbone)
│   ├── clap/                    # LAION-CLAP (audio-text embedding)
│   ├── imagebind/               # ImageBind (multi-modal embedding)
│   ├── dover/                   # DOVER (video quality assessment)
│   └── roberta-base/            # Roberta tokenizer/config (for CLAP)
├── assets/                      # Logo and images
└── README.md
```

> **Note:** Weight files (`.pth`, `.pt`, `.model`) are excluded from git via `.gitignore`. They must be downloaded separately — see [Download Pretrained Weights](#2-download-pretrained-weights).

## Quick Start

### 1. Setup Environment

Each metric group requires specific dependencies. We provide two setup options:

#### Option A: Separate conda environments (recommended)

This avoids dependency conflicts between metric groups. We provide requirements files and setup scripts:

```bash
# Clone this repo
git clone https://github.com/Jecci-cmd/mova_eval.git
cd mova_eval

# Create 4 conda environments (one per metric group)
bash scripts/setup_envs.sh

# Activate environment paths (must run before evaluation)
source scripts/set_env.sh
```

This creates:
| Environment | Metrics | Requirements |
|---|---|---|
| `mova_eval_visual` | VideoReward | `envs/requirements_visual.txt` |
| `mova_eval_av` | AV Quality + Lip Sync | `envs/requirements_av.txt` |
| `mova_eval_audio` | Audio IS + CLAP | `envs/requirements_audio.txt` |
| `mova_eval_dnsmos` | DNSMOS + Audio Amplitude | `envs/requirements_dnsmos.txt` |

#### Option B: Single environment

If you prefer one environment, install all dependencies together (may have version conflicts):

```bash
conda create -n mova_eval python=3.10 -y
conda activate mova_eval
pip install -r envs/requirements_visual.txt
pip install -r envs/requirements_av.txt
pip install -r envs/requirements_audio.txt
pip install -r envs/requirements_dnsmos.txt

# Install vendored model packages
pip install -e ./models/imagebind --no-deps
pip install -e ./models/dover --no-deps
pip install -e ./models/pytorchvideo --no-deps
pip install -e ./models/clap --no-deps
pip install -e ./metrics/av_quality/av_bench --no-deps
```

#### Using custom Python paths

If your environments are already set up elsewhere, set `PYTHON_*` environment variables to override:

```bash
export PYTHON_VIDEO_REWARD=/path/to/eval-visual/bin/python
export PYTHON_AV_QUALITY=/path/to/eval-av/bin/python
export PYTHON_AUDIO_QUALITY=/path/to/eval-audio/bin/python
export PYTHON_DNSMOS=/path/to/eval-dnsmos/bin/python
export PYTHON_AUDIO_AMPLITUDE="$PYTHON_DNSMOS"   # same as DNSMOS
export PYTHON_LIP_QUALITY="$PYTHON_AV_QUALITY"    # same as AV Quality
```

### 2. Download Pretrained Weights

Some evaluation metrics require pretrained model checkpoints that are **not bundled** with this repo (due to licensing and size).

```bash
# Interactive download with instructions (downloads all)
bash scripts/download_weights.sh

# Download specific metrics only
bash scripts/download_weights.sh --video_reward_only
bash scripts/download_weights.sh --av_quality_only
bash scripts/download_weights.sh --audio_is_clap_only
bash scripts/download_weights.sh --lip_sync_only
bash scripts/download_weights.sh --dover_only
```

Weights that need manual download (if auto-download fails):
- **PANNs Cnn14** → `metrics/audio_is_clap/pann_home/Cnn14_mAP=0.431.pth`

Weights auto-downloaded by the script:
- **Synchformer** (AudioSet-trained) → `metrics/av_quality/weights/synchformer_state_dict.pth` (from [a3s.fi](https://github.com/v-iashin/Synchformer), auto-converted to state_dict format)
- **VideoReward** checkpoint → `metrics/video_reward/checkpoints/` (from [KlingTeam/VideoReward](https://huggingface.co/KlingTeam/VideoReward))
- **LAION-CLAP** → `metrics/audio_is_clap/clap_ckpt/630k-audioset-fusion-best.pt` (from [Siyanl/clap-630k-audioset-fusion-best](https://huggingface.co/Siyanl/clap-630k-audioset-fusion-best))
- **SyncNet v2** → `models/wav2lip/evaluation/syncnet_python/data/syncnet_v2.model`
- **SFD face detector** → `models/wav2lip/evaluation/syncnet_python/detectors/s3fd/weights/sfd_face.pth`
- **ImageBind** → `$TORCH_HOME/hub/checkpoints/imagebind_huge.pth` (from `dl.fbaipublicfiles.com`)
- **DOVER** → `models/dover/pretrained_weights/DOVER.pth` (from [GitHub releases](https://github.com/QualityAssessment/DOVER/releases/download/v0.1.0/DOVER.pth))
- **PANNs Cnn14 for av_bench** → `metrics/av_quality/pann_home/Cnn14_16k_mAP=0.438.pth` (16kHz, used by DeSync) and `Cnn14_mAP=0.431.pth` (32kHz)

Weights auto-downloaded on first use (by model code, requires network):
- **Qwen2-VL-2B-Instruct** (base model for VideoReward) — from [HuggingFace](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct), or set `QWEN2VL_LOCAL_PATH`
- **Roberta-base** (for CLAP text branch) — from HuggingFace, or place at `models/roberta-base/`

Weights already included (committed to repo):
- **DNSMOS ONNX** models → `metrics/dnsmos/DNSMOS/` (4 ONNX files, ~4MB total)
- **Roberta-base tokenizer + config + weights** → `models/roberta-base/` (478MB; if missing after clone, download `pytorch_model.bin` from [HuggingFace roberta-base](https://huggingface.co/FacebookAI/roberta-base))

### 3. Run Evaluation

#### Basic Usage

Use `--input_dir` to specify the directory containing generated videos organized in the step/category/ layout:

```bash
bash scripts/run_eval.sh \
    --input_dir /path/to/experiment/eval_video_8s \
    --prompt_meta_json /path/to/benchmark.json \
    --video_second 8
```

Alternatively, specify `--checkpoint_dir` and `--video_save_path_subdir_name` separately:

```bash
bash scripts/run_eval.sh \
    --checkpoint_dir /path/to/experiment \
    --video_save_path_subdir_name eval_video_8s \
    --prompt_meta_json /path/to/benchmark.json \
    --video_second 8
```

Resume (skip already-completed metrics):

```bash
bash scripts/run_eval.sh \
    --input_dir /path/to/experiment/eval_video_8s \
    --prompt_meta_json /path/to/benchmark.json \
    --video_second 8 \
    --resume
```

> **Note:** This toolkit is evaluation-only. To generate videos with MOVA, see the [MOVA repository](https://github.com/OpenMOSS/MOVA).

### Evaluation Types

| `--eval_type` | Metrics Run |
|----------------|-------------|
| `eval` (default) | All 6 metric groups |
| `without_lip` | All except Lip Sync |
| `lip_only` | Lip Sync only |
| `amp_only` | Audio Amplitude + DNSMOS only |
| `video_only` | VideoReward only |

### Offline Mode

By default, missing model weights are auto-downloaded from HuggingFace on first use. To force offline mode (no network access):

```bash
bash scripts/run_eval.sh --offline --input_dir /path/to/videos ...
# or set environment variable:
MOVA_EVAL_OFFLINE=1 bash scripts/run_eval.sh --input_dir /path/to/videos ...
```

## Input Data Format

### Checkpoint directory structure

```
checkpoint_dir/
├── video_save_path_subdir_name/
│   ├── step_105000/
│   │   ├── category_a/
│   │   │   ├── video_001.mp4
│   │   │   └── video_002.mp4
│   │   └── category_b/
│   │       └── video_003.mp4
│   └── step_200000/
│       └── ...
```

### Prompt Meta JSON (nested format)

A JSON file mapping video categories and item IDs to text prompts:

```json
{
    "category_a": {
        "item_001": {
            "prompt": "A woman walking in the park",
            "video_prompt": "A woman walking in the park",
            "audio_prompt": ["Footsteps on gravel"],
            "speech_prompt": {"speaker": "", "text": ""},
            "first_frame_path": ""
        }
    }
}
```

For [Verse-Bench](https://huggingface.co/datasets/dorni/Verse-Bench) evaluation, we provide `verse_bench_prompts.json` in the repo root. It contains all 600 items (set1, set2, set3) with video/audio/speech prompts ready to use:

```bash
bash scripts/run_eval.sh \
    --input_dir /path/to/your/eval_video_8s \
    --prompt_meta_json verse_bench_prompts.json \
    --video_second 8
```

### prompts.json (auto-generated)

The pipeline automatically generates a flat `prompts.json` in each category directory using `scripts/convert_prompts.py`. This maps video filename stems to prompt text:

```json
{
    "video_001": "A woman walking in the park",
    "video_002": "Waves crashing on the shore"
}
```

### Converting from other formats

Use `scripts/convert_prompts.py` to convert:

```bash
# From nested benchmark JSON (prompt_meta_json format)
python scripts/convert_prompts.py \
    --prompt_meta_json benchmark.json \
    --video_dir /path/to/videos \
    --output /path/to/videos/prompts.json

# From generation_state.json (used by some inference pipelines)
python scripts/convert_prompts.py \
    --generation_state /path/to/videos/generation_state.json \
    --output /path/to/videos/prompts.json

# From a flat prompts JSON (one prompt per line or simple dict)
python scripts/convert_prompts.py \
    --flat_prompts /path/to/prompts.json \
    --video_dir /path/to/videos \
    --output /path/to/videos/prompts.json
```

## Running Individual Metrics

Each metric can be run standalone on a flat directory of videos (without the step/category/ layout). Use `--input_dir_direct` for standalone mode; the `-i` / `--exp_root` flag is for pipeline mode only (used by `run_eval.sh`).

```bash
# VideoReward (requires GPU; prompts optional in direct mode)
python metrics/video_reward/eval_video_reward.py \
    --input_dir_direct /path/to/videos \
    --reward_model ./metrics/video_reward/checkpoints \
    --fps 2

# AV Quality (DeSync, IB-Score, AV-Align)
python metrics/av_quality/eval_av_quality.py \
    --input_dir_direct /path/to/videos \
    --duration 8.0

# Audio IS + CLAP (CLAP requires --prompt_meta_json; IS works without it)
python metrics/audio_is_clap/eval_audio_is_clap.py \
    --input_dir_direct /path/to/videos

# DNSMOS
python metrics/dnsmos/eval_dnsmos.py \
    --input_dir_direct /path/to/videos

# Audio Amplitude
python metrics/audio_amplitude/eval_audio_amplitude.py \
    --input_dir_direct /path/to/videos

# Lip Sync (no prompts needed)
python models/wav2lip/evaluation/syncnet_python/eval_lip_sync.py \
    --input_dir_direct /path/to/videos
```

## Output Format

Each metric produces:
1. **Per-video JSON files** alongside the video files
2. **Aggregated results file** with mean scores across all videos

Example output for a step/category directory:

```
/path/to/videos/
├── video_001.mp4
├── video_001_eval_audio_amplitude_score.json
├── video_001_eval_dnsmos_score.json
├── video_001_av_score.json
├── video_001_fps_2_visual_score.json
├── video_001_eval_audio_score.json
├── video_001_lip_score.json
├── eval_audio_amplitude_results.json     # Aggregated amplitude
├── eval_dnsmos_results.json              # Aggregated DNSMOS
├── eval_av_quality_results.json          # Aggregated AV quality
├── eval_video_reward_results.json        # Aggregated VideoReward
├── eval_audio_is_clap_results.json       # Aggregated IS + CLAP
└── eval_lip_sync_results.json            # Aggregated lip sync
```

## Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `PYTHON_VIDEO_REWARD` | Python path for VideoReward | `python` |
| `PYTHON_AV_QUALITY` | Python path for AV Quality | `python` |
| `PYTHON_AUDIO_QUALITY` | Python path for IS+CLAP | `python` |
| `PYTHON_DNSMOS` | Python path for DNSMOS | `python` |
| `PYTHON_AUDIO_AMPLITUDE` | Python path for Amplitude | `python` |
| `PYTHON_LIP_QUALITY` | Python path for Lip Sync | `python` |
| `MOVA_EVAL_OFFLINE` | Force offline mode (no HF downloads) | `0` |
| `QWEN2VL_LOCAL_PATH` | Local path to Qwen2-VL-2B-Instruct | Auto-detect |
| `TORCH_HOME` | Root dir for torch model caches (ImageBind, etc.) | Auto-detect |

`TORCH_HOME` controls where ImageBind weights are looked up (`$TORCH_HOME/checkpoints/imagebind_huge.pth`). The pipeline automatically searches common paths; set this variable if your weights are in a custom location.

HuggingFace models (e.g., Qwen2-VL-2B-Instruct used by VideoReward) are cached in the default `~/.cache/huggingface/` directory. Set `HF_HOME` or `TRANSFORMERS_CACHE` to override.

> **Note on optional dependencies:**
> - **`descript-audiotools`**: Provides more accurate LUFS loudness measurement for Audio Amplitude. If not installed, `pyloudnorm` is used as a fallback. Install with `pip install descript-audiotools`.
> - **`scenedetect`**: Used by Lip Sync for scene boundary detection. The current code uses the scenedetect 0.6+ API. If you encounter import errors, ensure `scenedetect>=0.6.0,<1.0.0`.

## Third-Party Components

This toolkit includes code from the following open-source projects:

- **PyTorchVideo** (Meta) - Apache 2.0 - Video understanding models
- **LAION-CLAP** - MIT - Contrastive language-audio pretraining
- **ImageBind** (Meta) - CC-BY-NC-4.0 - Multi-modal embedding
- **Wav2Lip** - BSD-3-Clause - Lip sync generation and evaluation
- **DOVER** - Apache 2.0 - Video quality assessment
- **DNSMOS** - MIT - Deep noise suppression MOS
- **Synchformer** - Apache 2.0 - Audio-video synchronization

Please refer to each component's directory for specific license terms.

> **Note on licensing:** While this toolkit is released under Apache 2.0, the ImageBind component uses CC-BY-NC-4.0, which restricts commercial use. If you plan to use this toolkit commercially, you must exclude the ImageBind-based metric (IB-Score) or obtain a separate license for ImageBind.

## Citation

If you find our work helpful, please cite the MOVA paper and this evaluation toolkit:

```bibtex
@misc{openmoss_mova_2026,
  title         = {MOVA: Towards Scalable and Synchronized Video-Audio Generation},
  author        = {{SII-OpenMOSS Team} and Donghua Yu and Mingshu Chen and Qi Chen and Qi Luo and Qianyi Wu and Qinyuan Cheng and Ruixiao Li and Tianyi Liang and Wenbo Zhang and Wenming Tu and Xiangyu Peng and Yang Gao and Yanru Huo and Ying Zhu and Yinze Luo and Yiyang Zhang and Yuerong Song and Zhe Xu and Zhiyu Zhang and Chenchen Yang and Cheng Chang and Chushu Zhou and Hanfu Chen and Hongnan Ma and Jiaxi Li and Jingqi Tong and Junxi Liu and Ke Chen and Shimin Li and Songlin Wang and Wei Jiang and Zhaoye Fei and Zhiyuan Ning and Chunguo Li and Chenhui Li and Ziwei He and Zengfeng Huang and Xie Chen and Xipeng Qiu},
  year          = {2026},
  month         = feb,
  eprint        = {2602.08794},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2602.08794},
  url           = {https://arxiv.org/abs/2602.08794},
  note          = {Technical report. Corresponding authors: Xie Chen and Xipeng Qiu. Project leaders: Qinyuan Cheng and Tianyi Liang.}
}
```

This toolkit builds on the following papers. If you use specific metrics, please also cite the corresponding work:

```bibtex
@inproceedings{girdhar2023imagebind,
  title     = {ImageBind: One Embedding Space To Bind Them All},
  author    = {Rohit Girdhar and Alaaeldin El-Nouby and Zhuang Liu and Mannat Singh and Kalyan Vasudev Alwala and Armand Joulin and Ishan Misra},
  booktitle = {CVPR},
  year      = {2023}
}

@inproceedings{kong2020panns,
  title     = {PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition},
  author    = {Qiuqiang Kong and Yin Cao and Turab Iqbal and Yuxuan Wang and Wenwu Wang and Mark D. Plumbley},
  booktitle = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  year      = {2020}
}

@inproceedings{iashin2024synchformer,
  title     = {Taming Visually Guided Sound Generation},
  author    = {Vladimir Iashin and Esa Rahtu},
  booktitle = {BMVC},
  year      = {2024}
}

@article{wu2023clap,
  title   = {Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  author  = {Yusong Wu and Ke Chen and Tianyu Zhang and Yuchen Hui and Taylor Berg-Kirkpatrick and Shlomo Dubnov},
  journal = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  year    = {2023},
  volume  = {31},
  pages   = {3254--3268}
}

@inproceedings{prajwal2020wav2lip,
  title     = {A Lip Sync Expert Is All You Need for Speech to Lip Generation In the Wild},
  author    = {K R Prajwal and Rudrabha Mukhopadhyay and Vinay P. Namboodiri and C. V. Jawahar},
  booktitle = {ACM MM},
  year      = {2020}
}

@inproceedings{wu2023dover,
  title     = {Exploring Video Quality Assessment on User Generated Contents},
  author    = {Teo and Timothy Wu and Hao Ning and Zhihao Jia and Shuweis},
  booktitle = {ACM MM},
  year      = {2023}
}

@inproceedings{reddy2022dnsmos,
  title     = {DNSMOS: A Non-Intrusive Perceptual Objective Speech Quality Metric to Evaluate Noise Suppressors},
  author    = {Chandan K. A. Reddy and Vishak Gopal and Ross Cutler},
  booktitle = {ICASSP},
  year      = {2022}
}

@article{liu2024videoreward,
  title   = {VideoReward: Better Video Generation through Human Preference Alignment with AI Feedback},
  author  = {Tianyi Liu and Yuliang Cai and Zhihao Jia},
  journal = {arXiv preprint arXiv:2412.14414},
  year    = {2024}
}
```

## License

This evaluation toolkit is released under the Apache 2.0 License. Individual components may have their own licenses - see above.
