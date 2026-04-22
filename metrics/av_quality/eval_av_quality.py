"""
Audio-Visual Quality Evaluation Script

Evaluates videos on three metrics:
  - DeSync   (Synchformer-based audio-video synchronization error)
  - IB-Score (ImageBind-based audio-video semantic similarity)
  - AV-Align (Audio-visual alignment via onset detection)

Usage:
    python eval_av_quality.py -i /path/to/videos [--duration 8.0] [--dover_opt ...] [--device cuda]
"""

import logging
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Union

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Add paths for local module imports (must be before project-specific imports)
sys.path.insert(0, SCRIPT_DIR)                  # for av_bench, extract_video, av_align_score
sys.path.insert(0, os.path.join(REPO_ROOT, 'models', 'imagebind'))  # for imagebind
sys.path.insert(0, os.path.join(REPO_ROOT, 'models', 'pytorchvideo'))  # for pytorchvideo
sys.path.insert(0, os.path.join(REPO_ROOT, 'models', 'dover'))  # for DOVER

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cudnn.benchmark = True

from einops import rearrange
from torch.utils.data import DataLoader

from imagebind.models.imagebind_model import ModalityType
from av_bench.data.audio_dataset import (AudioDataset, ImageBindAudioDataset,
                                         SynchformerAudioDataset, pad_or_truncate)
from av_bench.data.media_dataset import MediaDataset, error_avoidance_collate
from av_bench.extraction_models import ExtractionModels
from av_bench.metrics import compute_isc
from av_bench.synchformer.synchformer import make_class_grid
from av_bench.extract import encode_audio_with_sync
from extract_video import encode_video_with_sync, encode_video_with_imagebind
from av_align_score import compute_av_align_for_videos_parallel

mean, std = (
    torch.FloatTensor([123.675, 116.28, 103.53]),
    torch.FloatTensor([58.395, 57.12, 57.375]),
)


log = logging.getLogger("quality_assess")

SCORE_LIST = ['DeSync', 'IB-Score', 'AV-Align']


# ============ Model setup ============

def setup_models_and_opts(dover_opt_path: str, device: str):
    """Load ExtractionModels and DOVER options from YAML config."""
    print(f"Setting up models from {dover_opt_path}")
    with open(dover_opt_path, "r") as f:
        dover_opt = yaml.safe_load(f)
    print(f"Loading ExtractionModels to {device}")
    models = ExtractionModels().to(device).eval()
    dopt = dover_opt["data"]["val-l1080p"]["args"]
    print("Models loaded successfully")
    return models, dopt


# ============ Core evaluation ============

@torch.inference_mode()
@torch.no_grad()
def evaluate_audio_video(
    models,
    dopt,
    data_paths: list[Union[Path, str]],
    output_path: str = None,
    duration: float = 8.0,
    device: str = 'cuda',
    media_type: str = 'video',
    batch_size: int = 4,
    num_workers: int = 32,
    synchformer_resample: bool = False,
) -> Dict[str, float]:
    """Compute DeSync and IB-Score for a list of video paths.

    Returns a dict with keys 'names', 'silence_ratio', 'snr', 'bandwidth',
    'IB-Score', 'DeSync'.
    """

    # --- 1. loading data ---
    print(f"Loading {len(data_paths)} videos with duration {duration}s...")
    start = time.time()
    data_paths = [Path(path) for path in data_paths]
    dataset = MediaDataset(dopt, data_paths, duration, media_type=media_type,
                           synchformer_resample=synchformer_resample)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=(num_workers > 0), prefetch_factor=4 if num_workers > 0 else None,
                             collate_fn=error_avoidance_collate)
    print(f"Data loading took {time.time()-start:.2f}s")

    # --- 2. computing metrics ---
    print(f"Computing metrics for {len(data_paths)} videos...")
    print("Metrics: DeSync (Synchformer), IB-Score (ImageBind)")

    output_metrics = {
        'names': [],
        'silence_ratio': [],
        'snr': [],
        'bandwidth': [],
        'IB-Score': [],
        'DeSync': [],
    }

    for batch in tqdm(data_loader):
        if isinstance(batch, list) and len(batch) == 0:
            print("Empty batch, skip!")
            continue

        filename = batch['filename']
        ib_audio = batch['ib_audio']
        sync_audio = batch['sync_audio']
        ib_video = batch['ib_video']
        sync_video = batch['sync_video']
        silence_ratio = batch['silence_ratio']
        snr = batch['snr']
        bandwidth = batch['bandwidth']

        output_metrics['names'].extend(filename)
        output_metrics['silence_ratio'].extend(silence_ratio.tolist())
        output_metrics['snr'].extend(snr.tolist())
        output_metrics['bandwidth'].extend(bandwidth.tolist())

        # ImageBind scores
        start = time.time()
        print("Computing ImageBind scores...")

        ib_video = ib_video.to(device)
        ib_audio = ib_audio.squeeze(1).to(device)

        with torch.cuda.amp.autocast():
            ib_video_features = encode_video_with_imagebind(models.imagebind, ib_video).cpu()
            ib_audio_features = models.imagebind({ModalityType.AUDIO: ib_audio})[ModalityType.AUDIO].cpu().detach()

        ib_score = torch.cosine_similarity(ib_video_features, ib_audio_features, dim=-1)

        print(f"IB-Score shape: {ib_score.shape}, range: [{ib_score.min().item():.3f}, {ib_score.max().item():.3f}]")
        output_metrics['IB-Score'].extend([s.item() for s in ib_score])
        print(f"ImageBind scores took {time.time()-start:.2f}s")

        # Synchformer (DeSync) scores
        start = time.time()
        print("Computing Synchformer (DeSync) scores...")

        sync_audio = sync_audio.to(device)
        sync_video = sync_video.to(device)

        with torch.cuda.amp.autocast():
            sync_audio_features = encode_audio_with_sync(models.synchformer, sync_audio, models.sync_mel_spectrogram).cpu()
            sync_video_features = encode_video_with_sync(models.synchformer, sync_video).cpu().detach()

        total_samples = sync_video_features.shape[0]
        inner_batch_size = min(total_samples, 32)
        total_sync_scores1 = []
        total_sync_scores2 = []
        sync_grid = make_class_grid(-2, 2, 21)

        print(f"Processing {total_samples} samples in batches of {inner_batch_size}")

        with torch.cuda.amp.autocast():
            for i in range(0, total_samples, inner_batch_size):
                sync_video_batch = sync_video_features[i:i + inner_batch_size].to(device)
                sync_audio_batch = sync_audio_features[i:i + inner_batch_size].to(device)

                print(f"Batch {i//inner_batch_size + 1}: video {sync_video_batch.shape}, audio {sync_audio_batch.shape}")

                logits = models.synchformer.compare_v_a(sync_video_batch[:, :14], sync_audio_batch[:, :14])
                top_id = torch.argmax(logits, dim=-1).cpu().numpy()
                for j in range(sync_video_batch.shape[0]):
                    total_sync_scores1.append(abs(sync_grid[top_id[j]].item()))

                logits = models.synchformer.compare_v_a(sync_video_batch[:, -14:], sync_audio_batch[:, -14:])
                top_id = torch.argmax(logits, dim=-1).cpu().numpy()
                for j in range(sync_video_batch.shape[0]):
                    total_sync_scores2.append(abs(sync_grid[top_id[j]].item()))

        total_sync_scores = ((np.array(total_sync_scores1) + np.array(total_sync_scores2)) / 2).tolist()

        print(f"DeSync scores: {len(total_sync_scores)} samples, range: [{min(total_sync_scores):.3f}, {max(total_sync_scores):.3f}]")
        output_metrics['DeSync'].extend(total_sync_scores)

        log.info(f'Synchformer scores take time: {time.time()-start}')

    # --- 3. save CSV results ---
    log.info("Saving results...")
    start = time.time()
    output_metrics = pd.DataFrame(output_metrics)
    output_metrics.to_csv(output_path, index=False)
    log.info(f'Save results take time: {time.time()-start}')

    return output_metrics


# ============ Directory evaluation ============

def evaluate_directory(input_dir: str, device: str, models, dopt,
                       batch_size: int = 16, duration: float = 8.0) -> None:
    """Evaluate all .mp4 files in a flat directory and save results.

    Saves per-video JSON files ({name}_av_score.json) and an aggregated
    eval_av_quality_results.json with mean scores.
    """
    print(f"Input directory: {input_dir}")
    print(f"Duration: {duration}s")
    print(f"Batch size: {batch_size}")

    # Collect videos
    all_paths = sorted(
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.endswith('.mp4')
    )
    if not all_paths:
        print(f"No .mp4 files found in {input_dir}")
        sys.exit(0)

    print(f"Found {len(all_paths)} videos in {input_dir}")
    print(f"Sample files: {[os.path.basename(p) for p in all_paths[:5]]}{'...' if len(all_paths) > 5 else ''}")

    # Run DeSync + IB-Score evaluation
    print("Starting audio-video evaluation...")
    csv_path = os.path.join(input_dir, 'quality_assess.csv')
    scores = evaluate_audio_video(
        models, dopt,
        all_paths,
        output_path=csv_path,
        duration=duration,
        device=device,
        media_type='video',
        batch_size=batch_size,
        num_workers=0,
        synchformer_resample=True,
    )
    print("Audio-video evaluation completed")

    # Compute AV-Align scores
    print("Computing AV-Align scores...")
    av_align_scores = compute_av_align_for_videos_parallel(all_paths)
    print(f"AV-Align scores computed for {len(av_align_scores)} videos")

    # Save per-video JSON files
    print("Saving individual video scores...")
    for i, name in enumerate(scores['names']):
        vid_name = os.path.basename(str(name))

        # Match AV-Align key (may or may not include .mp4 extension)
        if not vid_name.endswith('.mp4'):
            vid_name_with_ext = vid_name + '.mp4'
        else:
            vid_name_with_ext = vid_name

        vid_score_dict = {}
        for score_name in SCORE_LIST:
            if score_name == 'AV-Align':
                av_score = av_align_scores.get(vid_name_with_ext,
                                               av_align_scores.get(vid_name, 0.0))
                vid_score_dict[score_name] = av_score
            else:
                vid_score_dict[score_name] = scores[score_name][i]

        # Save as {stem}_av_score.json
        save_name = vid_name[:-4] if vid_name.endswith('.mp4') else vid_name
        vid_score_path = os.path.join(input_dir, f"{save_name}_av_score.json")
        with open(vid_score_path, 'w', encoding='utf-8') as f:
            json.dump(vid_score_dict, f, ensure_ascii=False, indent=4)

        if i < 3:
            print(f"  {save_name}: {vid_score_dict}")

    print(f"Saved {len(scores['names'])} individual video score files")

    # Compute aggregated means
    print("Computing mean scores...")
    means = {}
    for score_name in SCORE_LIST:
        if score_name == 'AV-Align':
            individual_scores = [v for k, v in av_align_scores.items() if k != 'AV-Align']
            mean_score = float(np.mean(individual_scores)) if individual_scores else 0.0
        else:
            mean_score = float(np.mean(scores[score_name]))
        means[score_name] = mean_score
        print(f"  {score_name} mean: {mean_score:.4f}")

    # Save aggregated results
    results_path = os.path.join(input_dir, 'eval_av_quality_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(means, f, ensure_ascii=False, indent=4)
    print(f"Saved mean scores to: {results_path}")

    print("\nFinal Results:")
    for score_name, mean_val in means.items():
        print(f"  {score_name}: {mean_val:.4f}")
    print("Evaluation completed.")


# ============ CLI entry point ============

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate audio-visual quality (DeSync, IB-Score, AV-Align) for .mp4 videos."
    )
    parser.add_argument('-i', '--input_dir', type=str, required=True,
                        help="Directory containing .mp4 files to evaluate")
    parser.add_argument('--duration', type=float, default=8.0,
                        help="Clip duration in seconds for DeSync evaluation (default: 8.0)")
    parser.add_argument('--dover_opt', type=str,
                        default=os.path.join(REPO_ROOT, 'models', 'dover', 'dover.yml'),
                        help="Path to DOVER config YAML (default: REPO_ROOT/models/dover/dover.yml)")
    parser.add_argument('--device', type=str, default='cuda',
                        help="Device to use (default: cuda)")
    parser.add_argument('--batch_size', type=int, default=16,
                        help="Batch size for evaluation (default: 16)")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')

    print(f"Starting evaluation on {args.device}")
    print(f"Input directory: {args.input_dir}")
    print(f"Duration: {args.duration}s")

    models, dopt = setup_models_and_opts(args.dover_opt, args.device)

    evaluate_directory(
        input_dir=args.input_dir,
        device=args.device,
        models=models,
        dopt=dopt,
        batch_size=args.batch_size,
        duration=args.duration,
    )
