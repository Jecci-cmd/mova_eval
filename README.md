# MOVA Eval

Evaluation toolkit for **MOVA** (Multi-modal Open Video Generation Model), providing a comprehensive suite of metrics for assessing audio-visual video generation quality.

## Metrics Overview

| # | Metric | Script | What it measures | Higher/Lower is better |
|---|--------|--------|------------------|----------------------|
| 1 | **Audio Amplitude & Loudness** | `metrics/audio_amplitude/eval_audio_amplitude.py` | RMS amplitude, LUFS loudness | Context-dependent |
| 2 | **DNSMOS (P808 MOS)** | `metrics/dnsmos/eval_dnsmos.py` | Audio speech quality (no-reference) | Higher |
| 3 | **DeSync** | `metrics/av_quality/eval_av_quality.py` | Audio-video synchronization offset (Synchformer) | Lower |
| 4 | **IB-Score** | `metrics/av_quality/eval_av_quality.py` | Audio-visual semantic alignment (ImageBind cosine sim) | Higher |
| 5 | **AV-Align** | `metrics/av_quality/eval_av_quality.py` | Audio-onset / optical-flow alignment (IoU) | Higher |
| 6 | **VideoReward** | `metrics/video_reward/eval_video_reward.py` | Visual Quality (VQ), Motion Quality (MQ), Text Alignment (TA), Overall | Higher |
| 7 | **IS (Inception Score)** | `metrics/audio_is_clap/eval_audio_is_clap.py` | Audio diversity/quality (PANNs Cnn14) | Higher |
| 8 | **CLAP Score** | `metrics/audio_is_clap/eval_audio_is_clap.py` | Audio-text alignment (cosine similarity) | Higher |
| 9 | **LSE-D** | `models/wav2lip/evaluation/syncnet_python/eval_lip_sync.py` | Lip sync error distance (SyncNet) | Lower |
| 10 | **LSE-C** | `models/wav2lip/evaluation/syncnet_python/eval_lip_sync.py` | Lip sync error confidence (SyncNet) | Higher |

## Directory Structure

```
mova_eval/
├── scripts/
│   ├── run_eval.sh              # Main evaluation pipeline
│   ├── convert_prompts.py       # Convert prompt formats to prompts.json
│   └── download_weights.sh      # Download pretrained model weights
├── metrics/
│   ├── video_reward/            # VideoReward (VQ/MQ/TA/Overall)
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
└── README.md
```

> **Note:** Weight files (`.pth`, `.pt`, `.model`) are excluded from git via `.gitignore`. They must be downloaded separately — see [Download Pretrained Weights](#2-download-pretrained-weights).

## Quick Start

### 1. Setup Environment

```bash
# Clone this repo
git clone <repo-url> mova_eval
cd mova_eval

# Install dependencies
pip install torch torchvision torchaudio numpy tqdm librosa soundfile pyloudnorm onnxruntime einops pandas pyyaml transformers accelerate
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
- **PANNs Cnn14 for av_bench** → `metrics/av_quality/av_bench/pann_home/Cnn14_mAP=0.431.pth`

Weights auto-downloaded on first use (by model code, requires network):
- **Qwen2-VL-2B-Instruct** (base model for VideoReward) — from [HuggingFace](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct), or set `QWEN2VL_LOCAL_PATH`
- **Roberta-base** (for CLAP text branch) — from HuggingFace, or place at `models/roberta-base/`

Weights already included (small, committed to repo):
- **DNSMOS ONNX** models → `metrics/dnsmos/DNSMOS/`
- **Roberta-base tokenizer + model** → `models/roberta-base/`

### 3. Run Evaluation

#### Mode 1: Infer + Eval (full pipeline: checkpoint → inference → evaluation)

Pass model checkpoint directory and inference script. The pipeline will:
1. Run model inference to generate videos
2. Evaluate all generated videos

```bash
bash scripts/run_eval.sh \
    --checkpoint_dir /path/to/experiment \
    --video_save_path_subdir_name eval_video_8s \
    --prompt_meta_json /path/to/benchmark.json \
    --video_second 8 \
    --infer_script /path/to/infer_script.sh \
    --specific_steps 105000
```

The inference script must accept these arguments:
- `--checkpoint_dir <path>` — Checkpoint root directory
- `--prompt_meta_json <path>` — Benchmark prompt JSON
- `--output_subdir <name>` — Output subdirectory name
- `--video_second <int>` — Video duration (optional)
- `--specific_steps <steps>` — Step numbers (optional)

Pass extra arguments to the inference script via `--infer_extra_args`:

```bash
bash scripts/run_eval.sh \
    --checkpoint_dir /path/to/experiment \
    --video_save_path_subdir_name eval_video_8s \
    --prompt_meta_json /path/to/benchmark.json \
    --video_second 8 \
    --infer_script /path/to/infer_script.sh \
    --infer_extra_args "--num_frames 129 --resolution 480p"
```

#### Mode 2: Eval Only (evaluate existing inference results)

If you already have generated videos in the step/category/ layout, skip inference and only run evaluation:

```bash
bash scripts/run_eval.sh \
    --input_dir /path/to/experiment/eval_video_8s \
    --prompt_meta_json /path/to/benchmark.json \
    --video_second 8 \
    --specific_steps 105000
```

Resume (skip already-completed metrics):

```bash
bash scripts/run_eval.sh \
    --input_dir /path/to/experiment/eval_video_8s \
    --prompt_meta_json /path/to/benchmark.json \
    --video_second 8 \
    --resume
```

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
            "first_frame_path": "/path/to/reference.png"
        }
    }
}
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

Each metric can be run standalone on a flat directory of videos:

```bash
# VideoReward (requires prompts.json)
python metrics/video_reward/eval_video_reward.py \
    -i /path/to/videos \
    --prompts_json /path/to/videos/prompts.json \
    --fps 2

# AV Quality (DeSync, IB-Score, AV-Align)
python metrics/av_quality/eval_av_quality.py \
    -i /path/to/videos \
    --duration 8.0

# Audio IS + CLAP (CLAP requires prompts.json)
python metrics/audio_is_clap/eval_audio_is_clap.py \
    -i /path/to/videos \
    --prompts_json /path/to/videos/prompts.json

# DNSMOS
python metrics/dnsmos/eval_dnsmos.py \
    -i /path/to/videos

# Audio Amplitude
python metrics/audio_amplitude/eval_audio_amplitude.py \
    -i /path/to/videos

# Lip Sync (no prompts needed)
python models/wav2lip/evaluation/syncnet_python/eval_lip_sync.py \
    -i /path/to/videos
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

HuggingFace models (e.g., Qwen2-VL-2B-Instruct used by VideoReward) are cached in the default `~/.cache/huggingface/` directory. Set `HF_HOME` or `TRANSFORMERS_CACHE` to override.

## Third-Party Components

This toolkit includes code from the following open-source projects:

- **PyTorchVideo** (Meta) - Apache 2.0 - Video understanding models
- **LAION-CLAP** - MIT - Contrastive language-audio pretraining
- **ImageBind** (Meta) - CC-BY-NC - Multi-modal embedding
- **Wav2Lip** - BSD-3-Clause - Lip sync generation and evaluation
- **DOVER** - Apache 2.0 - Video quality assessment
- **DNSMOS** - MIT - Deep noise suppression MOS
- **Synchformer** - Apache 2.0 - Audio-video synchronization

Please refer to each component's directory for specific license terms.

## License

This evaluation toolkit is released under the Apache 2.0 License. Individual components may have their own licenses - see above.
