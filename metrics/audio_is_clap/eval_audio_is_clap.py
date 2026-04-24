"""
Audio Inception Score (IS) + CLAP Score evaluation script.

Usage:
    # IS + CLAP (with prompts):
    python eval_audio_is_clap.py -i /path/to/videos --prompts_json /path/to/prompts.json

    # IS only (no prompts):
    python eval_audio_is_clap.py -i /path/to/videos

    If --prompts_json is not provided, the script looks for prompts.json in the
    input directory. If not found, only IS is computed (CLAP is skipped).

prompts.json format (flat dict mapping filename without .mp4 to prompt text):
    {
        "video_001": "A woman walking in the park",
        "video_002": "Waves crashing on the shore"
    }
"""

import os
import sys
import io
import json
import subprocess
from typing import Dict, List, Optional, Tuple

# Offline mode: only activate if MOVA_EVAL_OFFLINE is set (or if already set by parent script)
if os.environ.get("MOVA_EVAL_OFFLINE", "0") == "1":
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from tqdm import tqdm
import librosa
import pyloudnorm as pyln

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, 'models', 'clap', 'src'))       # for laion_clap
sys.path.insert(0, os.path.join(REPO_ROOT, 'models', 'clap', 'src', 'laion_clap'))  # for clap_module

from IS import Cnn14Extractor, calculate_inception_score, device, sr

import laion_clap
from clap_module.factory import load_state_dict
from transformers import RobertaTokenizer, RobertaModel

# ── FIX: monkey-patch broken data.py and hook.py ──
# Original mova_eval's laion_clap.training.data.get_audio_features was simplified
# and is broken. We replace it with the original working version from the reference
# evaluation codebase. We also monkey-patch CLAP_Module.get_audio_embedding_from_data
# because hook.py imports get_audio_features locally, so module-level patching alone
# doesn't affect it.
import laion_clap.training.data as _data_mod
import laion_clap.hook as _hook_mod
from data_fix import get_audio_features as _fixed_get_audio_features
from data_fix import int16_to_float32 as _fixed_int16_to_float32
from data_fix import float32_to_int16 as _fixed_float32_to_int16

# Patch module-level references
_data_mod.get_audio_features = _fixed_get_audio_features
_hook_mod.get_audio_features = _fixed_get_audio_features

# Patch the method on the class so instances use the fixed version
def _fixed_get_audio_embedding_from_data(self, x, use_tensor=False):
    self.model.eval()
    audio_input = []
    for audio_waveform in x:
        if not use_tensor:
            audio_waveform = _fixed_int16_to_float32(_fixed_float32_to_int16(audio_waveform))
            audio_waveform = torch.from_numpy(audio_waveform).float()
        temp_dict = {}
        temp_dict = _fixed_get_audio_features(
            temp_dict, audio_waveform, 480000,
            data_truncating='fusion' if self.enable_fusion else 'rand_trunc',
            data_filling='repeatpad',
            audio_cfg=self.model_cfg['audio_cfg'],
            require_grad=audio_waveform.requires_grad
        )
        audio_input.append(temp_dict)
    audio_embed = self.model.get_audio_embedding(audio_input)
    if not use_tensor:
        audio_embed = audio_embed.detach().cpu().numpy()
    return audio_embed

laion_clap.CLAP_Module.get_audio_embedding_from_data = _fixed_get_audio_embedding_from_data
# ── END FIX ──


torch.serialization.add_safe_globals([np.core.multiarray.scalar])


# ---------------------------------------------------------------------------
# Audio extraction
# ---------------------------------------------------------------------------

def extract_audio_from_video_memory(video_path: str, target_sr: int = 44100) -> np.ndarray:
    """Extract audio from a video file into a numpy array (mono, float32)."""
    cmd = [
        "ffmpeg", "-i", video_path, "-f", "wav", "-acodec", "pcm_s16le",
        "-ar", str(target_sr), "-ac", "2", "pipe:1", "-loglevel", "error"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, _ = proc.communicate()
    audio, _ = librosa.load(io.BytesIO(out), sr=target_sr, mono=True)
    return audio


# ---------------------------------------------------------------------------
# Audio dtype helpers
# ---------------------------------------------------------------------------

def int16_to_float32(x: np.ndarray) -> np.ndarray:
    return (x / 32767.0).astype(np.float32)


def float32_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, a_min=-1.0, a_max=1.0)
    return (x * 32767.0).astype(np.int16)


# ---------------------------------------------------------------------------
# CLAP helpers
# ---------------------------------------------------------------------------

def clap_single_score(model, text_emb: torch.Tensor, audio: np.ndarray, sr: int = 48000) -> float:
    """Compute CLAP cosine similarity between a single audio clip and a text embedding.

    *audio* should be at *sr* Hz (default 48000, matching CLAP training).
    """
    audio = pyln.normalize.peak(audio, -1.0)
    audio = audio.reshape(1, -1)
    audio = torch.from_numpy(int16_to_float32(float32_to_int16(audio))).float().to(device)

    with torch.no_grad():
        audio_embeddings = model.get_audio_embedding_from_data(x=audio, use_tensor=True).to(device)
    cosine_sim = torch.nn.functional.cosine_similarity(
        audio_embeddings,
        text_emb.unsqueeze(0).to(device),
        dim=1,
        eps=1e-8,
    )[0]
    return float(cosine_sim.item())


def precompute_text_embeddings(clap_model, prompts: List[str]) -> Dict[str, torch.Tensor]:
    """Pre-compute text embeddings for a list of unique prompts."""
    print("Extracting text embeddings from prompts...")
    text_embs: Dict[str, torch.Tensor] = {}
    for prompt in tqdm(prompts, desc="Computing text embeddings"):
        with torch.no_grad():
            emb = clap_model.get_text_embedding([prompt], use_tensor=True)[0].to(device)
        text_embs[prompt] = emb
    return text_embs


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def setup_models(compute_clap: bool = True) -> Tuple[Cnn14Extractor, Optional[object]]:
    """Load IS (Cnn14) and optionally CLAP models.  Returns (is_model, clap_model_or_None)."""
    print("Loading Cnn14 model for IS...")
    is_model = Cnn14Extractor()

    clap_model = None
    if compute_clap:
        print("Loading CLAP model...")
        clap_model = laion_clap.CLAP_Module(enable_fusion=True, device=str(device))

        roberta_local = os.path.join(REPO_ROOT, 'models', 'roberta-base')
        roberta_local_alt = os.path.join(SCRIPT_DIR, 'roberta-base')  # downloaded by download_weights.sh
        clap_local = os.path.join(SCRIPT_DIR, 'clap_ckpt')
        clap_ckpt = "630k-audioset-fusion-best.pt"

        if os.path.isdir(roberta_local) and os.listdir(roberta_local):
            print(f"[INFO] Using local roberta-base: {roberta_local}")
            tokenizer = RobertaTokenizer.from_pretrained(roberta_local, local_files_only=True)
            text_encoder = RobertaModel.from_pretrained(roberta_local, local_files_only=True).to(device)
        elif os.path.isdir(roberta_local_alt) and os.listdir(roberta_local_alt):
            print(f"[INFO] Using local roberta-base: {roberta_local_alt}")
            tokenizer = RobertaTokenizer.from_pretrained(roberta_local_alt, local_files_only=True)
            text_encoder = RobertaModel.from_pretrained(roberta_local_alt, local_files_only=True).to(device)
        else:
            print("[WARN] Local roberta-base not found, downloading 'roberta-base' from HuggingFace Hub")
            tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
            text_encoder = RobertaModel.from_pretrained("roberta-base").to(device)

        clap_model.tokenize = tokenizer
        clap_model.model.text_branch = text_encoder

        pkg = load_state_dict(os.path.join(clap_local, clap_ckpt))
        pkg.pop("text_branch.embeddings.position_ids", None)
        clap_model.model.load_state_dict(pkg, strict=False)
        clap_model.eval()

    return is_model, clap_model


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_prompts(prompts_json_path: Optional[str], input_dir: str) -> Dict[str, str]:
    """
    Load a flat prompts.json mapping filename-without-.mp4 to prompt text.

    If prompts_json_path is None, looks for prompts.json inside input_dir.
    Returns an empty dict if no prompts file is found.
    """
    if prompts_json_path is None:
        auto_path = os.path.join(input_dir, "prompts.json")
        if os.path.isfile(auto_path):
            prompts_json_path = auto_path
            print(f"[INFO] Auto-detected prompts file: {auto_path}")
        else:
            print("[INFO] No prompts.json found; CLAP will be skipped (IS only)")
            return {}

    with open(prompts_json_path, 'r', encoding='utf-8') as f:
        prompts = json.load(f)

    if not isinstance(prompts, dict):
        print(f"[ERROR] prompts.json must be a flat JSON object, got {type(prompts).__name__}")
        sys.exit(1)

    print(f"[INFO] Loaded {len(prompts)} prompts from {prompts_json_path}")
    return prompts


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate_directory(
    input_dir: str,
    prompts: Dict[str, str],
) -> None:
    """
    Evaluate all .mp4 videos in *input_dir*.

    - IS is always computed across all videos.
    - CLAP is computed per-video when a matching prompt exists in *prompts*.
    - Results are written to ``eval_audio_is_clap_results.json`` in *input_dir*
      and to per-video ``<name>_eval_audio_score.json`` files.
    """
    compute_clap = len(prompts) > 0

    # Discover videos
    video_paths = sorted(
        os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith('.mp4')
    )
    if not video_paths:
        print(f"[ERROR] No .mp4 files found in {input_dir}")
        sys.exit(0)

    print(f"[INFO] Found {len(video_paths)} videos in {input_dir}")

    # Load models
    is_model, clap_model = setup_models(compute_clap=compute_clap)

    # Pre-compute CLAP text embeddings (if any prompts)
    text_embs: Dict[str, torch.Tensor] = {}
    if compute_clap:
        unique_prompts = list(set(prompts.values()))
        text_embs = precompute_text_embeddings(clap_model, unique_prompts)

    # Evaluate each video
    all_is_preds: List[np.ndarray] = []
    per_video_results: Dict[str, dict] = {}
    clap_scores: List[float] = []

    for video_path in tqdm(video_paths, desc="Evaluating videos (IS+CLAP)"):
        fname = os.path.basename(video_path)
        filename_key = os.path.splitext(fname)[0]

        # Extract audio for IS (PANNs requires 32kHz)
        try:
            audio_is = extract_audio_from_video_memory(video_path, target_sr=sr)
        except Exception as e:
            print(f"[WARN] Failed to extract audio from {fname}: {e}")
            continue

        result: dict = {}

        # IS
        try:
            wav_tensor = torch.tensor(audio_is, dtype=torch.float32).unsqueeze(0).to(device)
            prob = is_model(wav_tensor).squeeze().detach().cpu().numpy()
            all_is_preds.append(prob)
        except Exception as e:
            print(f"[WARN] IS calculation failed for {fname}: {e}")

        # CLAP — requires 48kHz audio (CLAP model is trained at 48kHz)
        CLAP_SR = 48000
        if compute_clap and filename_key in prompts:
            try:
                if sr != CLAP_SR:
                    audio_clap = extract_audio_from_video_memory(video_path, target_sr=CLAP_SR)
                else:
                    audio_clap = audio_is
                prompt = prompts[filename_key]
                text_emb = text_embs[prompt]
                clap_val = clap_single_score(clap_model, text_emb, audio_clap, CLAP_SR)
                result["CLAP"] = float(clap_val)
                clap_scores.append(clap_val)
            except Exception as e:
                print(f"[WARN] CLAP calculation failed for {fname}: {e}")
        elif compute_clap and filename_key not in prompts:
            print(f"[WARN] No prompt found for {fname}, skipping CLAP")

        per_video_results[filename_key] = result

        # Per-video JSON
        out_json = os.path.join(input_dir, f"{filename_key}_eval_audio_score.json")
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=4)

    # Aggregate IS
    if len(all_is_preds) == 0:
        is_score = 0.0
    else:
        all_is_array = np.vstack(all_is_preds)
        is_score = float(calculate_inception_score(all_is_array))

    # Write IS into per-video results (for backward compatibility with compare scripts)
    for key in per_video_results:
        per_video_results[key]["IS"] = is_score
        # Re-write per-video JSON with IS included
        out_json = os.path.join(input_dir, f"{key}_eval_audio_score.json")
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(per_video_results[key], f, ensure_ascii=False, indent=4)

    clap_mean = float(np.mean(clap_scores)) if clap_scores else None

    # Summary results
    summary = {
        "IS": float(is_score),
        "num_videos": len(video_paths),
        "per_video": per_video_results,
    }
    if clap_mean is not None:
        summary["CLAP_mean"] = clap_mean

    results_path = os.path.join(input_dir, "eval_audio_is_clap_results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    print(f"[INFO] IS score: {is_score:.4f}")
    if clap_mean is not None:
        print(f"[INFO] CLAP mean: {clap_mean:.4f} ({len(clap_scores)} videos)")
    else:
        print("[INFO] CLAP: skipped (no prompts)")
    print(f"[INFO] Results saved to: {results_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Audio IS + CLAP evaluation for generated videos"
    )
    parser.add_argument(
        '-i', '--input_dir', type=str, required=True,
        help="Directory containing .mp4 videos to evaluate",
    )
    parser.add_argument(
        '--prompts_json', type=str, default=None,
        help="Path to a flat JSON dict mapping filename (without .mp4) to prompt text. "
             "If not provided, looks for prompts.json in the input directory. "
             "If not found, only IS is computed.",
    )

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        parser.error(f"Input directory does not exist: {args.input_dir}")

    prompts = load_prompts(args.prompts_json, args.input_dir)
    evaluate_directory(args.input_dir, prompts)


if __name__ == "__main__":
    main()
