import json
import os
import sys
from collections.abc import Mapping

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# Offline mode: only activate if MOVA_EVAL_OFFLINE is set (or if already set by parent script)
# Default is online so that missing models can be auto-downloaded on first use.
if os.environ.get("MOVA_EVAL_OFFLINE", "0") == "1":
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Use decord for video reading when available (falls back to torchvision if decord not installed)
# Remove any forced torchvision backend to let the auto-detection work
os.environ.pop("FORCE_QWENVL_VIDEO_READER", None)

import torch

from vision_process import process_vision_info
from data import DataConfig
from utils import ModelConfig, PEFTLoraConfig, TrainingConfig
from utils import load_model_from_checkpoint
from train_reward import create_model_and_processor
from prompt_template import build_prompt


def load_configs_from_json(config_path):
    with open(config_path, "r") as f:
        config_dict = json.load(f)

    del config_dict["data_config"]["meta_data"]
    del config_dict["data_config"]["data_dir"]

    return config_dict["data_config"], None, config_dict["model_config"], config_dict["peft_lora_config"], \
           config_dict["inference_config"] if "inference_config" in config_dict else None


class VideoVLMRewardInference():
    def __init__(self, load_from_pretrained, load_from_pretrained_step=-1, device='cuda', dtype=torch.bfloat16):
        config_path = os.path.join(load_from_pretrained, "model_config.json")
        data_config, _, model_config, peft_lora_config, inference_config = load_configs_from_json(config_path)
        data_config = DataConfig(**data_config)
        model_config = ModelConfig(**model_config)
        peft_lora_config = PEFTLoraConfig(**peft_lora_config)

        training_args = TrainingConfig(
            load_from_pretrained=load_from_pretrained,
            load_from_pretrained_step=load_from_pretrained_step,
            gradient_checkpointing=False,
            disable_flash_attn2=False,
            bf16=True if dtype == torch.bfloat16 else False,
            fp16=True if dtype == torch.float16 else False,
            output_dir="",
        )

        model, processor, peft_config = create_model_and_processor(
            model_config=model_config,
            peft_lora_config=peft_lora_config,
            training_args=training_args,
        )

        self.device = device

        model, checkpoint_step = load_model_from_checkpoint(model, load_from_pretrained, load_from_pretrained_step)
        model.eval()

        self.model = model
        self.processor = processor

        self.model.to(self.device, dtype=dtype)

        self.data_config = data_config

        self.inference_config = inference_config

    def _norm(self, reward):
        if self.inference_config is None:
            return reward
        else:
            reward['VQ'] = (reward['VQ'] - self.inference_config['VQ_mean']) / self.inference_config['VQ_std']
            reward['MQ'] = (reward['MQ'] - self.inference_config['MQ_mean']) / self.inference_config['MQ_std']
            reward['TA'] = (reward['TA'] - self.inference_config['TA_mean']) / self.inference_config['TA_std']
            return reward

    def _pad_sequence(self, sequences, attention_mask, max_len, padding_side='right'):
        """
        Pad the sequences to the maximum length.
        """
        assert padding_side in ['right', 'left']
        if sequences.shape[1] >= max_len:
            return sequences, attention_mask

        pad_len = max_len - sequences.shape[1]
        padding = (0, pad_len) if padding_side == 'right' else (pad_len, 0)

        sequences_padded = torch.nn.functional.pad(sequences, padding, 'constant', self.processor.tokenizer.pad_token_id)
        attention_mask_padded = torch.nn.functional.pad(attention_mask, padding, 'constant', 0)

        return sequences_padded, attention_mask_padded

    def _prepare_input(self, data):
        """
        Prepare `inputs` before feeding them to the model, converting them to tensors if they are not already and
        handling potential state.
        """
        if isinstance(data, Mapping):
            return type(data)({k: self._prepare_input(v) for k, v in data.items()})
        elif isinstance(data, (tuple, list)):
            return type(data)(self._prepare_input(v) for v in data)
        elif isinstance(data, torch.Tensor):
            kwargs = {"device": self.device}
            return data.to(**kwargs)
        return data

    def _prepare_inputs(self, inputs):
        """
        Prepare `inputs` before feeding them to the model, converting them to tensors if they are not already and
        handling potential state.
        """
        inputs = self._prepare_input(inputs)
        if len(inputs) == 0:
            raise ValueError
        return inputs

    def prepare_batch(self, video_paths, prompts, fps=None, num_frames=None, max_pixels=None,):
        fps = self.data_config.fps if fps is None else fps
        num_frames = self.data_config.num_frames if num_frames is None else num_frames
        max_pixels = self.data_config.max_frame_pixels if max_pixels is None else max_pixels

        if num_frames is None:
            chat_data = [
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": f"file://{video_path}",
                                "max_pixels": max_pixels,
                                "fps": fps,
                                "sample_type": self.data_config.sample_type,
                            },
                            {"type": "text", "text": build_prompt(prompt, self.data_config.eval_dim, self.data_config.prompt_template_type)},
                        ],
                    },
                ] for video_path, prompt in zip(video_paths, prompts)
            ]
        else:
            chat_data = [
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": f"file://{video_path}",
                                "max_pixels": max_pixels,
                                "nframes": num_frames,
                                "sample_type": self.data_config.sample_type,
                            },
                            {"type": "text", "text": build_prompt(prompt, self.data_config.eval_dim, self.data_config.prompt_template_type)},
                        ],
                    },
                ] for video_path, prompt in zip(video_paths, prompts)
            ]
        image_inputs, video_inputs = process_vision_info(chat_data)

        batch = self.processor(
            text=self.processor.apply_chat_template(chat_data, tokenize=False, add_generation_prompt=True),
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            videos_kwargs={"do_rescale": True},
        )
        batch = self._prepare_inputs(batch)
        return batch

    def reward(self, video_paths, prompts, fps=None, num_frames=None, max_pixels=None, use_norm=True):
        """
        Inputs:
            video_paths: List[str], B paths of the videos.
            prompts: List[str], B prompts for the videos.
            eval_dims: List[str], N evaluation dimensions.
            fps: float, sample rate of the videos. If None, use the default value in the config.
            num_frames: int, number of frames of the videos. If None, use the default value in the config.
            max_pixels: int, maximum pixels of the videos. If None, use the default value in the config.
            use_norm: bool, whether to rescale the output rewards
        Outputs:
            Rewards: List[dict], N + 1 rewards of the B videos.
        """
        assert fps is None or num_frames is None, "fps and num_frames cannot be set at the same time."

        batch = self.prepare_batch(video_paths, prompts, fps, num_frames, max_pixels)
        input_ids = batch["input_ids"]  # (B, seq_len)

        # Get reward token IDs
        reward_token_names = ["<|VQ_reward|>", "<|MQ_reward|>", "<|TA_reward|>"]
        reward_token_ids = [self.processor.tokenizer.convert_tokens_to_ids(t) for t in reward_token_names]

        # Forward pass — need hidden_states from the inner model
        outputs = self.model(
            return_dict=True,
            output_hidden_states=True,
            **batch
        )

        # Extract rewards using the same logic as the original Qwen2VLRewardModelBT.forward():
        # 1. Get hidden_states from the model's inner forward
        # 2. Apply rm_head to ALL positions to get logits [B, L, N]
        # 3. Gather logits at special token positions via mask + diagonal
        # This matches the original code's approach exactly.
        hidden_states = outputs.hidden_states[-1]  # last layer hidden states [B, L, D]
        logits = self.model.rm_head(hidden_states)  # [B, L, N] where N=output_dim=1

        batch_size = input_ids.shape[0]

        # Build special token mask — same as original trainer.py Qwen2VLRewardModelBT
        special_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for special_token_id in reward_token_ids:
            special_token_mask = special_token_mask | (input_ids == special_token_id)

        # Gather: logits[special_token_mask] -> [B*3, N], reshape to [B, 3, N]
        pooled_logits = logits[special_token_mask, ...]
        pooled_logits = pooled_logits.view(batch_size, 3, -1)  # [B, 3, N]

        # Same logic as original Qwen2VLRewardModelBT.forward():
        # - output_dim == 3: use diagonal(dim1=1, dim2=2) to extract [B, 3]
        # - output_dim == 1: just flatten to [B, 3] (each special token has 1 scalar)
        output_dim = self.model.rm_head.out_features
        if output_dim == 3:
            pooled_logits = pooled_logits.diagonal(dim1=1, dim2=2)
        pooled_logits = pooled_logits.view(batch_size, -1)  # [B, 3]

        # Map to VQ/MQ/TA
        reward_results = []
        for i in range(batch_size):
            reward_vals = {
                'VQ': pooled_logits[i, 0].item(),
                'MQ': pooled_logits[i, 1].item(),
                'TA': pooled_logits[i, 2].item(),
            }
            reward_results.append(reward_vals)

        for i in range(len(reward_results)):
            if use_norm:
                reward_results[i] = self._norm(reward_results[i])
            reward_results[i]['Overall'] = reward_results[i]['VQ'] + reward_results[i]['MQ'] + reward_results[i]['TA']

        return reward_results


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def compute_overall_means(rewards_list):
    """Compute mean VQ, MQ, TA, and Overall across a list of per-video reward dicts."""
    return {
        'VQ': sum(r['VQ'] for r in rewards_list) / len(rewards_list),
        'MQ': sum(r['MQ'] for r in rewards_list) / len(rewards_list),
        'TA': sum(r['TA'] for r in rewards_list) / len(rewards_list),
        'Overall': sum(r['VQ'] + r['MQ'] + r['TA'] for r in rewards_list) / len(rewards_list),
    }


def get_video_frame_count(video_file_path):
    """Return total frame count for a video using OpenCV if available; otherwise None."""
    try:
        import cv2
    except Exception:
        return None
    try:
        cap = cv2.VideoCapture(str(video_file_path))
        if not cap.isOpened():
            return None
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return frame_count if frame_count > 0 else None
    except Exception:
        return None


def format_suffix(fps_val, frames_val):
    """Return a short suffix string indicating the sampling mode used."""
    if fps_val is not None:
        if float(fps_val).is_integer():
            return f"_fps_{int(fps_val)}"
        return f"_fps_{fps_val}"
    if frames_val is not None:
        return f"_frames_{int(frames_val)}"
    return ""


# ---------------------------------------------------------------------------
# Core evaluation logic
# ---------------------------------------------------------------------------

def eval_videos_with_prompts(inferencer, input_dir, prompts_dict, fps=None, frames=None, batch_size=50):
    """Evaluate all videos listed in *prompts_dict* and save per-video + aggregate results.

    Parameters
    ----------
    inferencer : VideoVLMRewardInference
        The loaded reward model.
    input_dir : str
        Directory containing the .mp4 video files.
    prompts_dict : dict
        Mapping from video stem (filename without .mp4) to prompt text.
    fps : float or None
        Fixed FPS sampling rate (mutually exclusive with *frames*).
    frames : int or None
        Fixed number of frames to sample (mutually exclusive with *fps*).
    batch_size : int
        Number of videos per inference batch.

    Returns
    -------
    bool
        True if evaluation completed successfully, False otherwise.
    """
    # Resolve video paths from the prompts dict
    videos, prompts, video_stems = [], [], []
    missing = []
    for stem, prompt_text in prompts_dict.items():
        video_path = os.path.join(input_dir, stem + ".mp4")
        if os.path.exists(video_path):
            videos.append(video_path)
            prompts.append(prompt_text)
            video_stems.append(stem)
        else:
            missing.append(stem)

    if not videos:
        print(f"[ERROR] No videos found in {input_dir} matching the provided prompts.")
        return False

    print(f"  Videos to evaluate : {len(videos)}")
    if missing:
        print(f"  Missing videos     : {len(missing)}")
        for m in missing[:5]:
            print(f"    - {m}.mp4")
        if len(missing) > 5:
            print(f"    ... and {len(missing) - 5} more")

    if fps is not None and frames is not None:
        print("[ERROR] Please provide only one of --fps or --frames, not both.")
        return False

    # Run reward inference
    all_rewards = []
    per_video_suffix = {}

    if fps is not None:
        print(f"  Sampling mode      : fixed FPS = {fps}")
        for i in range(0, len(videos), batch_size):
            batch_videos = videos[i:i + batch_size]
            batch_prompts = prompts[i:i + batch_size]
            with torch.no_grad():
                batch_rewards = inferencer.reward(batch_videos, batch_prompts, fps=fps, use_norm=True)
            all_rewards.extend(batch_rewards)
        for p in videos:
            per_video_suffix[p] = format_suffix(fps, None)
    elif frames is not None:
        print(f"  Sampling mode      : fixed frames = {frames}")
        for i in range(0, len(videos), batch_size):
            batch_videos = videos[i:i + batch_size]
            batch_prompts = prompts[i:i + batch_size]
            with torch.no_grad():
                batch_rewards = inferencer.reward(batch_videos, batch_prompts, num_frames=frames, use_norm=True)
            all_rewards.extend(batch_rewards)
        for p in videos:
            per_video_suffix[p] = format_suffix(None, frames)
    else:
        print("  Sampling mode      : auto-detect frames per video")
        for i in range(0, len(videos), batch_size):
            batch_videos = videos[i:i + batch_size]
            batch_prompts = prompts[i:i + batch_size]
            for p, prm in zip(batch_videos, batch_prompts):
                frames_val = get_video_frame_count(p)
                with torch.no_grad():
                    res = inferencer.reward([p], [prm], num_frames=frames_val, use_norm=True)
                all_rewards.extend(res)
                per_video_suffix[p] = format_suffix(None, frames_val)

    if not all_rewards:
        print("[ERROR] No rewards produced.")
        return False

    # Save per-video reward JSONs
    for vid_path, stem, reward in zip(videos, video_stems, all_rewards):
        suffix = per_video_suffix.get(vid_path, "")
        vid_score_path = os.path.join(input_dir, f"{stem}{suffix}_visual_score.json")
        with open(vid_score_path, 'w', encoding='utf-8') as f:
            json.dump(reward, f, ensure_ascii=False, indent=4)

    # Save aggregated results
    overall = compute_overall_means(all_rewards)
    results = {
        'per_video': {stem: reward for stem, reward in zip(video_stems, all_rewards)},
        'aggregated': overall,
    }
    output_json = os.path.join(input_dir, "eval_video_reward_results.json")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    # Print summary
    print(f"\n  === VideoReward Results ===")
    print(f"  VQ      : {overall['VQ']:.4f}")
    print(f"  MQ      : {overall['MQ']:.4f}")
    print(f"  TA      : {overall['TA']:.4f}")
    print(f"  Overall : {overall['Overall']:.4f}")
    print(f"  Results saved to : {output_json}")

    return True


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate videos with VideoReward (VQ / MQ / TA scores)."
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Directory containing .mp4 video files to evaluate.",
    )
    parser.add_argument(
        "--prompts_json", type=str, default=None,
        help="Path to prompts.json (flat dict: video_stem -> prompt text). "
             "If not specified, looks for prompts.json inside --input_dir.",
    )
    parser.add_argument(
        "--reward_model", type=str, default=None,
        help="Reward model checkpoint directory (default: <script_dir>/checkpoints)",
    )
    parser.add_argument(
        "--reward_step", type=int, default=11352,
        help="Reward model checkpoint step (default: 11352)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Device for inference (default: cuda:0)",
    )
    parser.add_argument(
        "--fps", type=float, default=None,
        help="FPS sampling rate; cannot be used with --frames",
    )
    parser.add_argument(
        "--frames", type=int, default=None,
        help="Number of frames to sample; cannot be used with --fps",
    )
    parser.add_argument(
        "--batch_size", type=int, default=50,
        help="Batch size for reward inference (default: 50)",
    )

    args = parser.parse_args()

    # Defaults
    if args.reward_model is None:
        args.reward_model = os.path.join(SCRIPT_DIR, "checkpoints")

    # Resolve prompts JSON path
    prompts_json_path = args.prompts_json
    if prompts_json_path is None:
        prompts_json_path = os.path.join(args.input_dir, "prompts.json")

    if not os.path.isfile(prompts_json_path):
        print(f"[ERROR] prompts.json not found: {prompts_json_path}")
        print("  Provide --prompts_json or place a prompts.json in the input directory.")
        sys.exit(1)

    # Load prompts
    with open(prompts_json_path, "r", encoding="utf-8") as f:
        prompts_dict = json.load(f)

    if not prompts_dict:
        print("[ERROR] prompts.json is empty.")
        sys.exit(1)

    # Validate input directory
    if not os.path.isdir(args.input_dir):
        print(f"[ERROR] Input directory does not exist: {args.input_dir}")
        sys.exit(1)

    # Validate fps/frames exclusivity
    if args.fps is not None and args.frames is not None:
        print("[ERROR] Please provide only one of --fps or --frames, not both.")
        sys.exit(1)

    # Print configuration
    print("=== VideoReward Evaluation ===")
    print(f"  Input directory : {args.input_dir}")
    print(f"  Prompts JSON    : {prompts_json_path} ({len(prompts_dict)} entries)")
    print(f"  Reward model    : {args.reward_model}")
    print(f"  Checkpoint step : {args.reward_step}")
    print(f"  Device          : {args.device}")
    print(f"  Batch size      : {args.batch_size}")
    if args.fps is not None:
        print(f"  FPS             : {args.fps}")
    elif args.frames is not None:
        print(f"  Frames          : {args.frames}")
    else:
        print(f"  Sampling        : auto-detect per video")

    # Load reward model
    print("\nLoading reward model ...")
    dtype = torch.bfloat16
    inferencer = VideoVLMRewardInference(
        load_from_pretrained=args.reward_model,
        load_from_pretrained_step=args.reward_step,
        device=args.device,
        dtype=dtype,
    )
    print("Reward model loaded.\n")

    # Run evaluation
    ok = eval_videos_with_prompts(
        inferencer,
        args.input_dir,
        prompts_dict,
        fps=args.fps,
        frames=args.frames,
        batch_size=args.batch_size,
    )

    if not ok:
        print("\n[ERROR] Evaluation failed. See messages above for details.")
        sys.exit(1)

    print("\n=== VideoReward Evaluation Completed ===")
