#!/usr/bin/env python3
"""DNSMOS Audio Quality Evaluation — P808 MOS score for video audio tracks."""

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from typing import Dict, List

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

SAMPLING_RATE = 16000
INPUT_LENGTH = 9.01


def extract_audio_from_video_to_file(video_path: str, target_sr: int = 16000) -> str:
    temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    temp_wav_path = temp_wav.name
    temp_wav.close()
    cmd = [
        "ffmpeg", "-i", video_path, "-f", "wav", "-acodec", "pcm_s16le",
        "-ar", str(target_sr), "-ac", "1", temp_wav_path, "-loglevel", "error", "-y"
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return temp_wav_path
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Failed to extract audio from {video_path}: {e}")
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
        raise


class ComputeScore:
    def __init__(self, primary_model_path, p808_model_path, use_gpu=True) -> None:
        if use_gpu:
            print("Attempting GPU acceleration for ONNX models...")
            try:
                available_providers = ort.get_available_providers()
                if 'CUDAExecutionProvider' in available_providers:
                    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                    self.onnx_sess = ort.InferenceSession(primary_model_path, providers=providers)
                    self.p808_onnx_sess = ort.InferenceSession(p808_model_path, providers=providers)
                    primary_provider = self.onnx_sess.get_providers()[0]
                    if 'CUDA' in primary_provider:
                        print(f"Using GPU: {primary_provider}")
                        return
                    else:
                        print("GPU requested but not used, falling back to CPU...")
                else:
                    print("CUDAExecutionProvider not available, falling back to CPU...")
            except Exception as e:
                print(f"GPU init failed: {e}, falling back to CPU...")
        else:
            print("Using CPU for ONNX models...")

        providers = ['CPUExecutionProvider']
        self.onnx_sess = ort.InferenceSession(primary_model_path, providers=providers)
        self.p808_onnx_sess = ort.InferenceSession(p808_model_path, providers=providers)
        print("Models loaded on CPU")

    def audio_melspec(self, audio, n_mels=120, frame_size=320, hop_length=160, sr=16000, to_db=True):
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=frame_size+1, hop_length=hop_length, n_mels=n_mels)
        if to_db:
            mel_spec = (librosa.power_to_db(mel_spec, ref=np.max)+40)/40
        return mel_spec.T

    def get_polyfit_val(self, sig, bak, ovr, is_personalized_MOS):
        if is_personalized_MOS:
            p_ovr = np.poly1d([-0.00533021,  0.005101  ,  1.18058466, -0.11236046])
            p_sig = np.poly1d([-0.01019296,  0.02751166,  1.19576786, -0.24348726])
            p_bak = np.poly1d([-0.04976499,  0.44276479, -0.1644611 ,  0.96883132])
        else:
            p_ovr = np.poly1d([-0.06766283,  1.11546468,  0.04602535])
            p_sig = np.poly1d([-0.08397278,  1.22083953,  0.0052439 ])
            p_bak = np.poly1d([-0.13166888,  1.60915514, -0.39604546])
        sig_poly = p_sig(sig)
        bak_poly = p_bak(bak)
        ovr_poly = p_ovr(ovr)
        return sig_poly, bak_poly, ovr_poly

    def __call__(self, fpath, sampling_rate, is_personalized_MOS, only_p808=True):
        aud, input_fs = sf.read(fpath)
        fs = sampling_rate
        if input_fs != fs:
            audio = librosa.resample(aud, orig_sr=input_fs, target_sr=fs)
        else:
            audio = aud
        actual_audio_len = len(audio)
        len_samples = int(INPUT_LENGTH*fs)
        while len(audio) < len_samples:
            audio = np.append(audio, audio)

        num_hops = int(np.floor(len(audio)/fs) - INPUT_LENGTH)+1
        hop_len_samples = fs
        predicted_p808_mos = []

        if not only_p808:
            predicted_mos_sig_seg_raw = []
            predicted_mos_bak_seg_raw = []
            predicted_mos_ovr_seg_raw = []
            predicted_mos_sig_seg = []
            predicted_mos_bak_seg = []
            predicted_mos_ovr_seg = []

        for idx in range(num_hops):
            audio_seg = audio[int(idx*hop_len_samples) : int((idx+INPUT_LENGTH)*hop_len_samples)]
            if len(audio_seg) < len_samples:
                continue

            p808_input_features = np.array(self.audio_melspec(audio=audio_seg[:-160])).astype('float32')[np.newaxis, :, :]
            p808_oi = {'input_1': p808_input_features}
            p808_mos = self.p808_onnx_sess.run(None, p808_oi)[0][0][0]
            predicted_p808_mos.append(p808_mos)

            if not only_p808:
                input_features = np.array(audio_seg).astype('float32')[np.newaxis,:]
                oi = {'input_1': input_features}
                mos_sig_raw, mos_bak_raw, mos_ovr_raw = self.onnx_sess.run(None, oi)[0][0]
                mos_sig, mos_bak, mos_ovr = self.get_polyfit_val(mos_sig_raw, mos_bak_raw, mos_ovr_raw, is_personalized_MOS)
                predicted_mos_sig_seg_raw.append(mos_sig_raw)
                predicted_mos_bak_seg_raw.append(mos_bak_raw)
                predicted_mos_ovr_seg_raw.append(mos_ovr_raw)
                predicted_mos_sig_seg.append(mos_sig)
                predicted_mos_bak_seg.append(mos_bak)
                predicted_mos_ovr_seg.append(mos_ovr)

        clip_dict = {'filename': fpath, 'len_in_sec': actual_audio_len/fs, 'sr': fs}
        clip_dict['num_hops'] = num_hops
        clip_dict['P808_MOS'] = float(np.mean(predicted_p808_mos))

        if not only_p808:
            clip_dict['OVRL_raw'] = float(np.mean(predicted_mos_ovr_seg_raw))
            clip_dict['SIG_raw'] = float(np.mean(predicted_mos_sig_seg_raw))
            clip_dict['BAK_raw'] = float(np.mean(predicted_mos_bak_seg_raw))
            clip_dict['OVRL'] = float(np.mean(predicted_mos_ovr_seg))
            clip_dict['SIG'] = float(np.mean(predicted_mos_sig_seg))
            clip_dict['BAK'] = float(np.mean(predicted_mos_bak_seg))

        return clip_dict


def evaluate_video_list(
    compute_score: ComputeScore,
    video_paths: List[str],
    sample_rate: int = SAMPLING_RATE,
    is_personalized: bool = False,
    only_p808: bool = True,
) -> Dict[str, float]:
    dnsmos_scores: Dict[str, float] = {}
    for video_path in tqdm(video_paths, desc="DNSMOS"):
        if not video_path.endswith(".mp4"):
            continue
        temp_wav_path = None
        try:
            temp_wav_path = extract_audio_from_video_to_file(video_path, target_sr=sample_rate)
            result = compute_score(temp_wav_path, sample_rate, is_personalized, only_p808=only_p808)
            dnsmos_scores[video_path] = result['P808_MOS']
        except Exception as e:
            print(f"[WARN] Failed to process {os.path.basename(video_path)}: {e}. Skipping.")
        finally:
            if temp_wav_path and os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
    return dnsmos_scores


def save_per_video_scores(output_dir: str, dnsmos_scores: Dict[str, float]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for abs_video_path, p808_score in dnsmos_scores.items():
        base = os.path.basename(abs_video_path)
        save_name = base[:-4] if base.endswith('.mp4') else base
        out_json = os.path.join(output_dir, f"{save_name}_eval_dnsmos_score.json")
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump({"P808_MOS": float(p808_score)}, f, ensure_ascii=False, indent=4)


def evaluate_directory(input_dir: str, compute_score: ComputeScore, is_personalized: bool = False) -> None:
    """Evaluate all .mp4 videos in a flat directory and save results."""
    print(f"Input directory: {input_dir}")

    video_paths = sorted([os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith('.mp4')])
    if not video_paths:
        print(f"No .mp4 files found in {input_dir}")
        sys.exit(0)

    print(f"Found {len(video_paths)} videos")

    dnsmos_scores = evaluate_video_list(compute_score, video_paths, SAMPLING_RATE, is_personalized)
    save_per_video_scores(input_dir, dnsmos_scores)

    p808_mean = float(np.mean(list(dnsmos_scores.values()))) if dnsmos_scores else 0.0
    results = {"P808_MOS": p808_mean, "num_videos": len(dnsmos_scores)}

    results_path = os.path.join(input_dir, 'eval_dnsmos_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"Results saved to: {results_path}")
    print(f"P808_MOS mean: {p808_mean:.4f} ({len(dnsmos_scores)} videos)")


def main():
    parser = argparse.ArgumentParser(description="DNSMOS Audio Quality Evaluation")
    parser.add_argument('-i', '--input_dir', type=str, required=True,
                        help='Directory containing .mp4 videos to evaluate')
    parser.add_argument('--personalized_MOS', action='store_true',
                        help='Use personalized MOS model')
    parser.add_argument('--use_gpu', action='store_true',
                        help='Use GPU for ONNX inference (requires onnxruntime-gpu, default: True)')
    parser.add_argument('--no_gpu', dest='use_gpu', action='store_false',
                        help='Use CPU for ONNX inference')
    parser.set_defaults(use_gpu=True)
    args = parser.parse_args()

    p808_model_path = os.path.join(SCRIPT_DIR, 'DNSMOS', 'model_v8.onnx')
    if args.personalized_MOS:
        primary_model_path = os.path.join(SCRIPT_DIR, 'pDNSMOS', 'sig_bak_ovr.onnx')
    else:
        primary_model_path = os.path.join(SCRIPT_DIR, 'DNSMOS', 'sig_bak_ovr.onnx')

    compute_score = ComputeScore(primary_model_path, p808_model_path, use_gpu=args.use_gpu)
    evaluate_directory(args.input_dir, compute_score, args.personalized_MOS)


if __name__ == "__main__":
    main()
