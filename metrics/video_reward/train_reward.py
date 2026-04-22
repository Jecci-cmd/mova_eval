"""
Model creation utilities for VideoReward evaluation.

Provides `create_model_and_processor` to load a Qwen2-VL model with LoRA
adapters and a reward model head (rm_head), along with the matching processor.
"""

import os
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, AutoTokenizer

from utils import ModelConfig, PEFTLoraConfig, TrainingConfig

# Reward special tokens
REWARD_SPECIAL_TOKENS = ["<|VQ_reward|>", "<|MQ_reward|>", "<|TA_reward|>"]


def create_model_and_processor(
    model_config: ModelConfig,
    peft_lora_config: PEFTLoraConfig,
    training_args: TrainingConfig = None,
):
    """Create the Qwen2-VL reward model with LoRA adapters and the processor.

    Parameters
    ----------
    model_config : ModelConfig
        Model configuration (includes model_name_or_path, output_dim, etc.)
    peft_lora_config : PEFTLoraConfig
        LoRA configuration (lora_r, lora_alpha, target modules, etc.)
    training_args : TrainingConfig, optional
        Training arguments (used for dtype and device settings).

    Returns
    -------
    model : PeftModel
        The model with LoRA adapters and rm_head applied.
    processor : AutoProcessor
        The matching processor/tokenizer.
    peft_config : LoraConfig
        The PEFT LoRA configuration used.
    """
    from peft import LoraConfig, get_peft_model

    model_name_or_path = model_config.model_name_or_path

    # Resolve local model path:
    # 1. If QWEN2VL_LOCAL_PATH env var is set and points to a dir, use that
    # 2. If model_name_or_path is already a local dir, use as-is
    # 3. Otherwise, keep the HF hub name (requires offline cache or network)
    local_path = os.environ.get("QWEN2VL_LOCAL_PATH", "")
    if local_path and os.path.isdir(local_path):
        model_name_or_path = local_path
        print(f"[INFO] Using local Qwen2-VL from QWEN2VL_LOCAL_PATH: {local_path}")
    elif not os.path.isdir(model_name_or_path):
        print(f"[INFO] model_name_or_path '{model_name_or_path}' is not a local directory; "
              f"will try HF cache or set QWEN2VL_LOCAL_PATH env var")

    # Determine dtype
    if model_config.torch_dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif model_config.torch_dtype == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.bfloat16

    # Load base model
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        attn_implementation=model_config.attn_implementation,
        trust_remote_code=model_config.trust_remote_code,
    )

    # Load processor from local checkpoint if available, otherwise from model path
    processor = AutoProcessor.from_pretrained(model_name_or_path)

    # Add special reward tokens
    if model_config.use_special_tokens:
        tokenizer = processor.tokenizer
        num_added = tokenizer.add_tokens(REWARD_SPECIAL_TOKENS, special_tokens=True)
        if num_added > 0:
            model.resize_token_embeddings(len(tokenizer))
            print(f"[INFO] Added {num_added} reward special tokens, vocab size: {len(tokenizer)}")

    # Add reward model head (rm_head) — one scalar per reward dimension
    output_dim = model_config.output_dim  # typically 1
    hidden_size = model.config.hidden_size
    rm_head = torch.nn.Linear(hidden_size, output_dim, bias=False)
    model.rm_head = rm_head

    # Configure LoRA
    lora_target_modules = peft_lora_config.lora_target_modules
    if isinstance(lora_target_modules, str):
        lora_target_modules = [lora_target_modules]
    if lora_target_modules is None:
        # Default target modules for Qwen2-VL
        lora_target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    lora_namespan_exclude = peft_lora_config.lora_namespan_exclude
    if isinstance(lora_namespan_exclude, str):
        lora_namespan_exclude = [lora_namespan_exclude]

    peft_config = LoraConfig(
        r=peft_lora_config.lora_r,
        lora_alpha=peft_lora_config.lora_alpha,
        lora_dropout=peft_lora_config.lora_dropout,
        target_modules=lora_target_modules,
        modules_to_save=peft_lora_config.lora_modules_to_save,
        task_type=peft_lora_config.lora_task_type,
        use_rslora=peft_lora_config.use_rslora,
    )

    if lora_namespan_exclude:
        peft_config.layers_pattern = lora_namespan_exclude

    # Apply LoRA
    model = get_peft_model(model, peft_config)

    # Freeze/unfreeze components as configured
    if model_config.freeze_vision_tower:
        for param in model.base_model.model.visual.parameters():
            param.requires_grad = False

    if model_config.freeze_llm:
        for param in model.base_model.model.model.parameters():
            param.requires_grad = False

    if not model_config.tune_merger:
        for param in model.base_model.model.visual.merger.parameters():
            param.requires_grad = False

    # Print trainable params
    trainable, total = model.get_nb_trainable_parameters()
    print(f"[INFO] Trainable parameters: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.2f}%)")

    return model, processor, peft_config
