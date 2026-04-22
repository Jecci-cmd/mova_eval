#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lip sync evaluation using SyncNet (LSE-D / LSE-C).

Usage:
    python eval_lip_sync.py -i /path/to/videos

Evaluates all .mp4 files in the input directory and writes:
  - <video_name>_lip_score.json   (per-video results)
  - eval_lip_sync_results.json    (mean LSE-D and LSE-C across all videos)
"""

import os
import sys
import json
import glob
import shutil
import subprocess
from types import SimpleNamespace
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

# Ensure local modules are importable when executed from elsewhere
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from SyncNetInstance_calc_scores import SyncNetInstance  # noqa: E402


# ---------------------------------------------------------------------------
# Pipeline: face detection / tracking / cropping
# ---------------------------------------------------------------------------

def run_pipeline_for_video(video_path: str,
                           tmp_root: str,
                           reference: str = "wav2lip",
                           facedet_scale: float = 0.25,
                           min_face_size: int = 100,
                           conf_th: float = 0.9,
                           use_multi_scale: bool = False) -> None:
    """Run face detection/tracking/cropping pipeline to produce per-person crops.

    Outputs under tmp_root: pyavi, pyframes, pywork, pycrop, pytmp.
    """
    os.makedirs(tmp_root, exist_ok=True)
    run_py = os.path.join(SCRIPT_DIR, 'run_pipeline.py')
    cmd = [
        sys.executable, run_py,
        '--videofile', video_path,
        '--reference', reference,
        '--data_dir', tmp_root,
        '--facedet_scale', str(facedet_scale),
        '--min_face_size', str(min_face_size),
        '--conf_th', str(conf_th),
    ]
    if use_multi_scale:
        cmd.append('--use_multi_scale')
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# SyncNet scoring
# ---------------------------------------------------------------------------

def compute_lip_scores_from_crops(tmp_root: str,
                                  batch_size: int = 20,
                                  vshift: int = 15,
                                  reference: str = 'wav2lip') -> Tuple[Dict[str, float], float, float, float, float]:
    """Compute LSE-D (distance) and LSE-C (confidence) for each cropped person.

    Returns:
        per_person: dict mapping keys like 'person0_LSE-D', 'person0_LSE-C', ...
        mean_lse_d: mean of LSE-D across persons
        mean_lse_c: mean of LSE-C across persons
        max_C:      highest LSE-C among persons
        min_D:      lowest  LSE-D among persons
    """
    crop_dir = os.path.join(tmp_root, 'pycrop', reference)
    tmp_dir = os.path.join(tmp_root, 'pytmp')

    flist = sorted(glob.glob(os.path.join(crop_dir, '0*.avi')))

    per_person: Dict[str, float] = {}
    lse_ds: List[float] = []
    lse_cs: List[float] = []

    if not flist:
        return per_person, 0.0, 0.0, 0.0, 0.0

    # Prepare SyncNet
    model_path = os.path.join(SCRIPT_DIR, 'data', 'syncnet_v2.model')
    s = SyncNetInstance()
    s.loadParameters(model_path)

    # Minimal opt namespace for evaluate()
    opt = SimpleNamespace(
        tmp_dir=tmp_dir,
        reference=reference,
        vshift=vshift,
        batch_size=batch_size,
    )

    max_C_minus_D = -100.0
    max_C = 0.0
    min_D = 0.0

    for idx, avi in enumerate(flist):
        offset, conf, dist = s.evaluate(opt, videofile=avi)
        # conf -> LSE-C, dist -> LSE-D
        per_person[f'person{idx}_LSE-D'] = float(dist)
        per_person[f'person{idx}_LSE-C'] = float(conf)
        if float(conf) - float(dist) > max_C_minus_D:
            max_C_minus_D = float(conf) - float(dist)
            max_C = float(conf)
            min_D = float(dist)
        lse_ds.append(float(dist))
        lse_cs.append(float(conf))

    mean_lse_d = float(np.mean(lse_ds)) if lse_ds else 0.0
    mean_lse_c = float(np.mean(lse_cs)) if lse_cs else 0.0
    return per_person, mean_lse_d, mean_lse_c, max_C, min_D


# ---------------------------------------------------------------------------
# Per-video JSON output
# ---------------------------------------------------------------------------

def save_per_video_json(output_dir: str,
                        video_path: str,
                        per_person: Dict[str, float],
                        mean_lse_d: float,
                        mean_lse_c: float,
                        max_C: float,
                        min_D: float) -> None:
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.basename(video_path)
    save_name = base[:-4] if base.endswith('.mp4') else base
    out_json = os.path.join(output_dir, f"{save_name}_lip_score.json")
    to_save = dict(per_person)
    to_save['mean_LSE-D'] = float(mean_lse_d)
    to_save['mean_LSE-C'] = float(mean_lse_c)
    to_save['max_C_inperson'] = float(max_C)
    to_save['min_D_inperson'] = float(min_D)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(to_save, f, ensure_ascii=False, indent=4)


# ---------------------------------------------------------------------------
# Single-video evaluation (pipeline + scoring + cleanup)
# ---------------------------------------------------------------------------

def evaluate_one_video(video_path: str,
                       tmp_work_root: str,
                       batch_size: int,
                       facedet_scale: float,
                       min_face_size: int,
                       conf_th: float,
                       use_multi_scale: bool) -> Tuple[Dict[str, float] | None, float | None, float | None, float | None, float | None]:
    """Evaluate a single video. Returns (per_person, mean_lse_d, mean_lse_c, max_C, min_D)
    or (None, None, None, None, None) on failure."""
    reference = 'wav2lip'
    vid_stem = os.path.splitext(os.path.basename(video_path))[0]
    tmp_root = os.path.join(tmp_work_root, f"tmp_{vid_stem}")

    if os.path.exists(tmp_root):
        try:
            shutil.rmtree(tmp_root)
        except (OSError, FileNotFoundError) as e:
            print(f"[DEBUG] Failed to remove {tmp_root}: {e}, continuing...")
    os.makedirs(tmp_root, exist_ok=True)

    try:
        # Run pipeline; if it fails (e.g., detector crash), skip gracefully
        try:
            run_pipeline_for_video(
                video_path, tmp_root, reference=reference,
                facedet_scale=facedet_scale,
                min_face_size=min_face_size,
                conf_th=conf_th,
                use_multi_scale=use_multi_scale,
            )
        except Exception as e:
            print(f"[WARN] Pipeline failed for {video_path}: {e}. Skipping.")
            return None, None, None, None, None

        # Check if any frames were extracted; if not, skip
        frames_dir = os.path.join(tmp_root, 'pyframes', reference)
        frames_jpg = glob.glob(os.path.join(frames_dir, '*.jpg'))
        wav2lip_log = os.path.join(tmp_root, 'wav2lip.log')
        if (not frames_jpg) or (os.path.isfile(wav2lip_log) and '0 dets' in open(wav2lip_log, 'r', encoding='utf-8', errors='ignore').read()):
            print(f"[WARN] No face frames detected for {video_path}, skipping.")
            return None, None, None, None, None

        # Check if any crops were produced (face tracks)
        crop_dir = os.path.join(tmp_root, 'pycrop', reference)
        flist = glob.glob(os.path.join(crop_dir, '0*.avi'))
        if not flist:
            print(f"[WARN] No face detected in {video_path}, skipping.")
            return None, None, None, None, None

        per_person, mean_lse_d, mean_lse_c, max_C, min_D = compute_lip_scores_from_crops(
            tmp_root, batch_size=batch_size, vshift=15, reference=reference
        )
    finally:
        # Clean temporary artifacts for this video
        if os.path.exists(tmp_root):
            shutil.rmtree(tmp_root, ignore_errors=True)

    return per_person, mean_lse_d, mean_lse_c, max_C, min_D


# ---------------------------------------------------------------------------
# Directory-level evaluation
# ---------------------------------------------------------------------------

def evaluate_directory(input_dir: str,
                       batch_size: int = 20,
                       facedet_scale: float = 0.25,
                       min_face_size: int = 100,
                       conf_th: float = 0.9,
                       use_multi_scale: bool = False,
                       max_workers: int = 1) -> None:
    """Evaluate all .mp4 videos in *input_dir* for lip sync quality.

    Writes per-video JSON files and a summary ``eval_lip_sync_results.json``
    in *input_dir*.
    """
    print(f"[lip sync] Input directory: {input_dir}")
    print(f"[lip sync] Max workers: {max_workers}")

    video_paths = sorted(
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.endswith('.mp4')
    )
    if not video_paths:
        print(f"[lip sync] No .mp4 files found in {input_dir}")
        sys.exit(0)

    # Working tmp dir under input directory
    tmp_work_root = os.path.join(input_dir, 'tmp_dir_eval')
    if os.path.exists(tmp_work_root):
        shutil.rmtree(tmp_work_root, ignore_errors=True)
    os.makedirs(tmp_work_root, exist_ok=True)

    per_video_means_d: List[float] = []
    per_video_means_c: List[float] = []
    per_video_max_C: List[float] = []
    per_video_min_D: List[float] = []

    def _collect_result(video_path, result):
        per_person, mean_lse_d, mean_lse_c, max_C, min_D = result
        if per_person is None:
            return
        save_per_video_json(input_dir, video_path, per_person, mean_lse_d, mean_lse_c, max_C, min_D)
        per_video_means_d.append(mean_lse_d)
        per_video_means_c.append(mean_lse_c)
        per_video_max_C.append(max_C)
        per_video_min_D.append(min_D)

    if max_workers > 1:
        print(f"[lip sync] Using {max_workers} parallel workers")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    evaluate_one_video,
                    video_path, tmp_work_root, batch_size,
                    facedet_scale, min_face_size, conf_th, use_multi_scale,
                ): video_path
                for video_path in video_paths
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating (lip sync)"):
                video_path = futures[future]
                try:
                    _collect_result(video_path, future.result())
                except Exception as e:
                    print(f"[ERROR] Failed to process {video_path}: {e}")
    else:
        for video_path in tqdm(video_paths, desc="Evaluating (lip sync)"):
            result = evaluate_one_video(
                video_path, tmp_work_root, batch_size,
                facedet_scale, min_face_size, conf_th, use_multi_scale,
            )
            _collect_result(video_path, result)

    # Summary JSON
    summary = {
        'mean_LSE-D': float(np.mean(per_video_means_d)) if per_video_means_d else 0.0,
        'mean_LSE-C': float(np.mean(per_video_means_c)) if per_video_means_c else 0.0,
        'max_C_inperson': float(np.mean(per_video_max_C)) if per_video_max_C else 0.0,
        'min_D_inperson': float(np.mean(per_video_min_D)) if per_video_min_D else 0.0,
    }
    summary_path = os.path.join(input_dir, 'eval_lip_sync_results.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)
    print(f"[lip sync] Saved summary to: {summary_path}")
    print("[lip sync] Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Lip sync evaluation (LSE-D / LSE-C) using SyncNet. "
                    "Lip sync is reference-free -- no prompts needed."
    )
    parser.add_argument(
        '-i', '--input_dir', type=str, required=True,
        help='Directory containing .mp4 videos to evaluate',
    )
    parser.add_argument(
        '--batch_size', type=int, default=20,
        help='Batch size for SyncNet evaluation (default: 20)',
    )
    parser.add_argument(
        '--facedet_scale', type=float, default=0.25,
        help='Scale factor for face detection (default: 0.25)',
    )
    parser.add_argument(
        '--min_face_size', type=int, default=100,
        help='Minimum face size in pixels (default: 100)',
    )
    parser.add_argument(
        '--conf_th', type=float, default=0.9,
        help='Face detection confidence threshold (default: 0.9)',
    )
    parser.add_argument(
        '--use_multi_scale', action='store_true',
        help='Enable multi-scale face detection',
    )
    parser.add_argument(
        '--max_workers', type=int, default=1,
        help='Number of parallel workers for video processing (default: 1)',
    )

    args = parser.parse_args()

    if args.max_workers < 1:
        print("[WARN] max_workers must be >= 1, setting to 1")
        args.max_workers = 1

    print(f"[lip sync] Configuration:")
    print(f"  Input directory : {args.input_dir}")
    print(f"  Batch size      : {args.batch_size}")
    print(f"  Face det scale  : {args.facedet_scale}")
    print(f"  Min face size   : {args.min_face_size}")
    print(f"  Conf threshold  : {args.conf_th}")
    print(f"  Multi-scale     : {args.use_multi_scale}")
    print(f"  Max workers     : {args.max_workers}")

    evaluate_directory(
        input_dir=args.input_dir,
        batch_size=args.batch_size,
        facedet_scale=args.facedet_scale,
        min_face_size=args.min_face_size,
        conf_th=args.conf_th,
        use_multi_scale=args.use_multi_scale,
        max_workers=args.max_workers,
    )


if __name__ == '__main__':
    main()
