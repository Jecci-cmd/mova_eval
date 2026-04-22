#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Audio Amplitude and Loudness Evaluation Script
Computes audio amplitude (RMS) and loudness metrics for video audio tracks

Note: This script uses the same audio extraction method as train_dual_tower.py
to ensure consistency between training and evaluation.
"""

import argparse
import io
import json
import os
import subprocess
import tempfile
from typing import Dict, List

import torch
import numpy as np
from tqdm import tqdm

# torchcodec is the preferred decoder but may not work on all systems
# (e.g., FFmpeg / PyTorch version incompatibilities). Fall back to
# torchaudio + subprocess ffmpeg when torchcodec is unavailable.
try:
    from torchcodec.decoders import AudioDecoder
    _HAS_TORCHCODEC = True
except (ImportError, RuntimeError):
    _HAS_TORCHCODEC = False

# Try to import audiotools, with fallback for loudness calculation
try:
    from audiotools import AudioSignal
    AUDIOTOOLS_AVAILABLE = True
    print("✅ audiotools available")
except ImportError:
    AUDIOTOOLS_AVAILABLE = False
    print("⚠️ audiotools not available, will use pyloudnorm as fallback for loudness")
    try:
        import pyloudnorm as pyln
        PYLOUDNORM_AVAILABLE = True
    except ImportError:
        PYLOUDNORM_AVAILABLE = False
        print("⚠️ pyloudnorm not available either, loudness calculation disabled")

# Default sampling rate (same as train_dual_tower.py default: 22050)
SAMPLING_RATE = 48000


def extract_audio_from_video(video_path: str, target_sr: int = 48000, clip_duration_s=None):
    """Extract audio from video using AudioDecoder (same as train_dual_tower.py).

    This implementation matches train_dual_tower.py's extract_audio_from_video method
    to ensure consistency between training and evaluation.

    Args:
        video_path: Path to the input video file
        target_sr: Target sampling rate for audio
        clip_duration_s: Optional clip duration in seconds (if None, extracts full audio)

    Returns:
        Tuple of (waveform, sample_rate) where waveform is a torch.Tensor of shape (channels, samples)
    """
    if _HAS_TORCHCODEC:
        try:
            # Use AudioDecoder to extract audio from video (same as training)
            audio_decoder = AudioDecoder(video_path)
            samples = audio_decoder.get_samples_played_in_range(0, clip_duration_s)
            waveform, original_sr = samples.data, samples.sample_rate
        except (ValueError, RuntimeError) as e:
            print(f"[ERROR] Failed to extract audio from {video_path}: {e}")
            raise

        # Resample if needed (same as training)
        if target_sr and original_sr != target_sr:
            from torchaudio.functional import resample
            waveform = resample(waveform, original_sr, target_sr)
            original_sr = target_sr

        # Handle positive PTS offset by padding silence (same as training)
        if samples.pts_seconds > 0:
            pad_samples = int(round(samples.pts_seconds * original_sr))
            if pad_samples > 0:
                pad = torch.zeros((waveform.size(0), pad_samples), dtype=waveform.dtype, device=waveform.device)
                waveform = torch.cat([pad, waveform], dim=1)

        # Convert to mono (same as training)
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        return waveform, original_sr
    else:
        # Fallback: extract audio via ffmpeg subprocess + torchaudio
        import torchaudio
        cmd = [
            "ffmpeg", "-i", video_path, "-f", "wav", "-acodec", "pcm_s16le",
            "-ar", str(target_sr), "-ac", "1", "pipe:1", "-loglevel", "error",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, _ = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {video_path}")
        waveform, sr = torchaudio.load(io.BytesIO(out))
        # Resample if needed
        if sr != target_sr:
            from torchaudio.functional import resample
            waveform = resample(waveform, sr, target_sr)
            sr = target_sr
        # Convert to mono
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform, sr


def compute_audio_amplitude(waveform) -> float:
    """Compute RMS amplitude of audio waveform.
    
    Args:
        waveform: Audio waveform (torch.Tensor or numpy array)
        
    Returns:
        RMS amplitude value
    """
    # Convert to numpy if needed
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.cpu().numpy()
    
    rms = np.sqrt(np.mean(waveform ** 2))
    return float(rms)


def compute_audio_loudness(waveform, sr: int) -> float:
    """Compute audio loudness using audiotools or pyloudnorm.
    
    Args:
        waveform: Audio waveform (torch.Tensor or numpy array)
        sr: Sample rate
        
    Returns:
        Loudness value in LUFS
    """
    # Convert to numpy if needed
    if isinstance(waveform, torch.Tensor):
        waveform_np = waveform.cpu().numpy()
    else:
        waveform_np = waveform
    
    if AUDIOTOOLS_AVAILABLE:
        # Use audiotools (preferred method, same as training)
        # AudioSignal expects shape (channels, samples)
        if waveform_np.ndim == 1:
            waveform_2d = waveform_np[np.newaxis, :]
        else:
            waveform_2d = waveform_np.T if waveform_np.shape[0] > waveform_np.shape[1] else waveform_np
        
        audio_signal = AudioSignal(waveform_2d, sr)
        loudness = audio_signal.loudness()
        return float(loudness)
    
    elif PYLOUDNORM_AVAILABLE:
        # Fallback to pyloudnorm
        # Convert to 1D if needed
        if waveform_np.ndim > 1:
            waveform_np = waveform_np.flatten()
        
        meter = pyln.Meter(sr)  # create BS.1770 meter
        loudness = meter.integrated_loudness(waveform_np)
        return float(loudness)
    
    else:
        # No loudness library available
        return 0.0


def evaluate_video_list(
    video_paths: List[str],
    sample_rate: int = SAMPLING_RATE,
) -> Dict[str, Dict[str, float]]:
    """Evaluate a list of videos and return amplitude/loudness scores.
    
    Args:
        video_paths: List of video file paths
        sample_rate: Audio sampling rate
        
    Returns:
        Dictionary mapping video paths to scores.
        Failed videos are skipped (not included in results) to avoid affecting mean calculations.
    """
    scores: Dict[str, Dict[str, float]] = {}
    
    for video_path in tqdm(video_paths, desc="Evaluating audio amplitude/loudness"):
        if not video_path.endswith(".mp4"):
            continue
        
        try:
            # Extract audio from video
            waveform, sr = extract_audio_from_video(video_path, target_sr=sample_rate)
            
            # Compute amplitude (RMS)
            amplitude = compute_audio_amplitude(waveform)
            
            # Compute loudness
            loudness = compute_audio_loudness(waveform, sr)
            
            # Only add to scores if successful
            scores[video_path] = {
                'amplitude_rms': amplitude,
                'loudness_lufs': loudness
            }
        except Exception as e:
            # Skip failed videos (like IS/CLAP and Lip sync do)
            # This prevents failed videos from affecting the mean calculation
            print(f"[WARN] Failed to process {os.path.basename(video_path)}: {e}. Skipping.")
            continue
    
    return scores


def save_per_video_scores(
    output_dir: str,
    scores: Dict[str, Dict[str, float]],
) -> None:
    """Save individual JSON files for each video with amplitude/loudness scores."""
    os.makedirs(output_dir, exist_ok=True)
    for abs_video_path, score_dict in scores.items():
        base = os.path.basename(abs_video_path)
        save_name = base[:-4] if base.endswith('.mp4') else base
        out_json = os.path.join(output_dir, f"{save_name}_eval_audio_amplitude_score.json")
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(score_dict, f, ensure_ascii=False, indent=4)


def evaluate_direct_directory(
    input_dir: str,
) -> None:
    """Evaluate all videos in a flat directory (direct mode)."""
    print("Audio Amplitude/Loudness Evaluation")
    print(f"Input directory: {input_dir}")
    
    video_paths = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith('.mp4')]
    video_paths = sorted(video_paths)
    
    if not video_paths:
        print(f"No .mp4 files found in {input_dir}")
        import sys
        sys.exit(0)

    print(f"Found {len(video_paths)} videos")
    
    # Evaluate videos
    scores = evaluate_video_list(video_paths, SAMPLING_RATE)
    
    # Save per-video scores
    save_per_video_scores(input_dir, scores)
    
    # Compute and save means
    amplitude_values = [s['amplitude_rms'] for s in scores.values()]
    loudness_values = [s['loudness_lufs'] for s in scores.values()]
    
    amplitude_mean = float(np.mean(amplitude_values)) if len(amplitude_values) > 0 else 0.0
    loudness_mean = float(np.mean(loudness_values)) if len(loudness_values) > 0 else 0.0
    
    results = {
        'amplitude_rms': amplitude_mean,
        'loudness_lufs': loudness_mean,
        'num_videos': len(scores),
    }
    
    mean_json_path = os.path.join(input_dir, 'eval_audio_amplitude_results.json')
    with open(mean_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    
    print(f"Results saved to: {mean_json_path}")
    print(f"Amplitude RMS mean: {amplitude_mean:.6f}")
    print(f"Loudness LUFS mean: {loudness_mean:.2f}")
    print("Evaluation complete.")


def main():
    parser = argparse.ArgumentParser(description="Audio Amplitude and Loudness Evaluation")
    parser.add_argument('-i', '--input_dir', type=str, required=True,
                        help='Directory containing .mp4 videos to evaluate')
    args = parser.parse_args()
    evaluate_direct_directory(args.input_dir)


if __name__ == "__main__":
    main()

