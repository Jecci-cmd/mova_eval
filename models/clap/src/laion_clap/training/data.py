"""Audio feature extraction utilities for LAION-CLAP.

Provides get_audio_features, int16_to_float32, float32_to_int16
used by hook.py for audio embedding extraction.
"""
import numpy as np
import torch
import torchaudio
import librosa


def int16_to_float32(x):
    return (x / 32767.0).astype(np.float32)


def float32_to_int16(x):
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)


def get_audio_features(
    features,
    mel,
    max_len,
    data_truncating,
    data_filling,
    audio_cfg,
    require_grad=False,
):
    """Extract and pad/trpeat mel spectrogram features for CLAP audio encoder."""
    mel = mel.to(torch.float32)
    if audio_cfg.get("model_type", None) == "HTSAT":
        # For HTSAT models, the mel spectrogram is directly used
        # Pad or truncate to max_len
        if mel.shape[1] < max_len:
            if data_filling == "repeatpad":
                n_repeat = max_len // mel.shape[1] + 1
                mel = mel.repeat(1, n_repeat)
                mel = mel[:, :max_len]
            elif data_filling == "pad":
                pad_len = max_len - mel.shape[1]
                mel = torch.nn.functional.pad(mel, (0, pad_len), mode="constant", value=0)
        else:
            if data_truncating == "rand_trunc":
                start = torch.randint(0, mel.shape[1] - max_len + 1, (1,)).item()
                mel = mel[:, start:start + max_len]
            elif data_truncating == "fusion":
                # Split into chunks and average
                mel_fused = []
                chunk_size = max_len
                for i in range(0, mel.shape[1], chunk_size):
                    chunk = mel[:, i:i + chunk_size]
                    if chunk.shape[1] < chunk_size:
                        if data_filling == "repeatpad":
                            n_repeat = chunk_size // chunk.shape[1] + 1
                            chunk = chunk.repeat(1, n_repeat)
                            chunk = chunk[:, :chunk_size]
                        elif data_filling == "pad":
                            pad_len = chunk_size - chunk.shape[1]
                            chunk = torch.nn.functional.pad(chunk, (0, pad_len), mode="constant", value=0)
                    mel_fused.append(chunk)
                # Average all chunks
                mel = torch.stack(mel_fused).mean(dim=0)
            else:
                mel = mel[:, :max_len]
        features["mel_fusion"] = mel.unsqueeze(0) if mel.dim() == 2 else mel
    else:
        # For PANNs-based models
        features["waveform"] = mel.unsqueeze(0) if mel.dim() == 1 else mel

    return features
