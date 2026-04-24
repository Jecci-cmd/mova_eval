#!/bin/bash

# ======================================
# MOVA Evaluation Pipeline
# ======================================
# Evaluates generated videos across multiple dimensions:
#   1. Audio Amplitude & Loudness (RMS, LUFS)
#   2. DNSMOS Audio Quality (P808 MOS)
#   3. AV Quality (DeSync, IB-Score, AV-Align)
#   4. VideoReward (VQ, MQ, TA, Overall)
#   5. Audio IS + CLAP Score
#   6. Lip Sync (LSE-D, LSE-C)
#
# Two usage modes:
#
# Mode 1 - Infer + Eval (full pipeline: checkpoint → inference → evaluation):
#   Run model inference then evaluate the generated videos:
#     bash run_eval.sh \
#       --checkpoint_dir /path/to/experiment \
#       --video_save_path_subdir_name eval_video_8s \
#       --prompt_meta_json /path/to/benchmark.json \
#       --video_second 8 \
#       --infer_script /path/to/infer_script.sh \
#       --specific_steps 105000
#
# Mode 2 - Eval Only (evaluate existing inference results):
#   Evaluate videos already in a directory with step/category/ layout:
#     bash run_eval.sh \
#       --input_dir /path/to/experiment/eval_video_8s \
#       --prompt_meta_json /path/to/benchmark.json \
#       --video_second 8 \
#       --specific_steps 105000
#
# Environment variables can also be used (command-line args take precedence).
# ======================================

# Track failures across metrics
FAILED_METRICS=""

# ----- Resolve this script's directory -----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ----- Default Python interpreters -----
PYTHON_VIDEO_REWARD="${PYTHON_VIDEO_REWARD:-python}"
PYTHON_AV_QUALITY="${PYTHON_AV_QUALITY:-python}"
PYTHON_AUDIO_QUALITY="${PYTHON_AUDIO_QUALITY:-python}"
PYTHON_DNSMOS="${PYTHON_DNSMOS:-python}"
PYTHON_AUDIO_AMPLITUDE="${PYTHON_AUDIO_AMPLITUDE:-python}"
PYTHON_LIP_QUALITY="${PYTHON_LIP_QUALITY:-python}"

# ----- Script paths (relative to repo) -----
SCRIPT_VIDEO_REWARD="$REPO_ROOT/metrics/video_reward/eval_video_reward.py"
SCRIPT_AV_QUALITY="$REPO_ROOT/metrics/av_quality/eval_av_quality.py"
SCRIPT_AUDIO_QUALITY="$REPO_ROOT/metrics/audio_is_clap/eval_audio_is_clap.py"
SCRIPT_LIP_QUALITY="$REPO_ROOT/models/wav2lip/evaluation/syncnet_python/eval_lip_sync.py"
SCRIPT_DNSMOS="$REPO_ROOT/metrics/dnsmos/eval_dnsmos.py"
SCRIPT_AUDIO_AMPLITUDE="$REPO_ROOT/metrics/audio_amplitude/eval_audio_amplitude.py"

# ----- Required parameters (defaults from env vars) -----
CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
VIDEO_SAVE_PATH_SUBDIR_NAME="${VIDEO_SAVE_PATH_SUBDIR_NAME:-}"
PROMPT_META_JSON="${PROMPT_META_JSON:-}"
VIDEO_SECOND="${VIDEO_SECOND:-}"

# ----- Inference parameters -----
INFER_SCRIPT="${INFER_SCRIPT:-}"

# ----- Eval-only mode parameter -----
INPUT_DIR="${INPUT_DIR:-}"

# ----- Optional parameters -----
EVAL_TYPE="${EVAL_TYPE:-eval}"
SPECIFIC_STEPS="${SPECIFIC_STEPS:-}"
MAX_EXEC_COUNT="${MAX_EXEC_COUNT:-}"
RESUME="${RESUME:-}"
VIDEO_REWARD_FPS="${VIDEO_REWARD_FPS:-2}"
AV_QUALITY_DURATION="${AV_QUALITY_DURATION:-8.0}"
AV_QUALITY_BATCH_SIZE="${AV_QUALITY_BATCH_SIZE:-16}"

# Extra args to pass through to the inference script
INFER_EXTRA_ARGS="${INFER_EXTRA_ARGS:-}"

# ----- Parse command-line arguments -----
while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint_dir=*)   CHECKPOINT_DIR="${1#*=}"; shift ;;
    --checkpoint_dir)     CHECKPOINT_DIR="$2"; shift 2 ;;
    --video_save_path_subdir_name=*) VIDEO_SAVE_PATH_SUBDIR_NAME="${1#*=}"; shift ;;
    --video_save_path_subdir_name)   VIDEO_SAVE_PATH_SUBDIR_NAME="$2"; shift 2 ;;
    --prompt_meta_json=*) PROMPT_META_JSON="${1#*=}"; shift ;;
    --prompt_meta_json)   PROMPT_META_JSON="$2"; shift 2 ;;
    --video_second=*)     VIDEO_SECOND="${1#*=}"; shift ;;
    --video_second)       VIDEO_SECOND="$2"; shift 2 ;;
    --infer_script=*)     INFER_SCRIPT="${1#*=}"; shift ;;
    --infer_script)       INFER_SCRIPT="$2"; shift 2 ;;
    --input_dir=*)        INPUT_DIR="${1#*=}"; shift ;;
    --input_dir)          INPUT_DIR="$2"; shift 2 ;;
    --specific_steps=*)   SPECIFIC_STEPS="${1#*=}"; shift ;;
    --specific_steps)     SPECIFIC_STEPS="$2"; shift 2 ;;
    --eval_type=*)        EVAL_TYPE="${1#*=}"; shift ;;
    --eval_type)          EVAL_TYPE="$2"; shift 2 ;;
    --max_exec_count=*)   MAX_EXEC_COUNT="${1#*=}"; shift ;;
    --max_exec_count)     MAX_EXEC_COUNT="$2"; shift 2 ;;
    --resume)             RESUME=1; shift ;;
    --video_reward_fps=*) VIDEO_REWARD_FPS="${1#*=}"; shift ;;
    --av_quality_duration=*) AV_QUALITY_DURATION="${1#*=}"; shift ;;
    --av_quality_batch_size=*) AV_QUALITY_BATCH_SIZE="${1#*=}"; shift ;;
    --infer_extra_args=*) INFER_EXTRA_ARGS="${1#*=}"; shift ;;
    --infer_extra_args)   INFER_EXTRA_ARGS="$2"; shift 2 ;;
    --offline)            MOVA_EVAL_OFFLINE=1; shift ;;
    -h|--help)
      echo "Usage: $0 [options]"
      echo ""
      echo "Mode 1 - Infer + Eval (full pipeline: checkpoint → inference → evaluation):"
      echo "  --checkpoint_dir <path>                Checkpoint root directory"
      echo "  --video_save_path_subdir_name <name>   Video save subdirectory name"
      echo "  --prompt_meta_json <path>              Nested benchmark prompt JSON"
      echo "  --video_second <int>                   Video duration in seconds"
      echo "  --infer_script <path>                  Inference script to run (required)"
      echo ""
      echo "Mode 2 - Eval Only (evaluate existing inference results):"
      echo "  --input_dir <path>                     Directory with step/category/ layout"
      echo "  --prompt_meta_json <path>              Nested benchmark prompt JSON"
      echo "  --video_second <int>                   Video duration in seconds"
      echo ""
      echo "Optional:"
      echo "  --specific_steps <steps>               Comma-separated step numbers"
      echo "  --eval_type <type>                     eval / without_lip / lip_only / amp_only / video_only"
      echo "  --video_reward_fps <fps>               FPS for VideoReward sampling (default: 2)"
      echo "  --av_quality_duration <sec>            Duration for AV quality eval (default: 8.0)"
      echo "  --av_quality_batch_size <n>            Batch size for AV quality (default: 16)"
      echo "  --max_exec_count <n>                   Max evaluations (debug)"
      echo "  --resume                               Skip already-completed metrics"
      echo "  --infer_extra_args <args>              Extra args to pass to inference script"
      echo "  --offline                              Force offline mode (no HuggingFace downloads)"
      echo "  -h, --help                             Show this help"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# ----- Determine mode and validate parameters -----
MODE=""

if [ -n "$INPUT_DIR" ]; then
    # Eval-only mode: just need input_dir pointing to results
    MODE="eval_only"
elif [ -n "$CHECKPOINT_DIR" ] && [ -n "$VIDEO_SAVE_PATH_SUBDIR_NAME" ]; then
    if [ -z "$INFER_SCRIPT" ]; then
        echo "Error: infer+eval mode requires --infer_script." >&2
        echo "       Use --input_dir to evaluate existing results without inference." >&2
        exit 1
    fi
    if [ ! -f "$INFER_SCRIPT" ]; then
        echo "Error: Inference script not found: $INFER_SCRIPT" >&2
        exit 1
    fi
    MODE="infer_eval"
else
    echo "Error: Must specify either:" >&2
    echo "  --input_dir <path>                    (eval-only mode)" >&2
    echo "  --checkpoint_dir + --video_save_path_subdir_name + --infer_script  (infer+eval mode)" >&2
    exit 1
fi

# Set ulimit for many open files
ulimit -n 65535 2>/dev/null || true

# Offline mode: set to 1 to force all models to load from local paths only.
# Default is 0 (online) so that missing weights are auto-downloaded on first use.
# Set MOVA_EVAL_OFFLINE=1 or pass --offline to enable offline mode.
MOVA_EVAL_OFFLINE="${MOVA_EVAL_OFFLINE:-0}"
if [ "$MOVA_EVAL_OFFLINE" -eq 1 ]; then
    export TRANSFORMERS_OFFLINE=1
    export HF_HUB_OFFLINE=1
fi

# Local Qwen2-VL model path for VideoReward (set QWEN2VL_LOCAL_PATH if not in default location)
if [ -z "$QWEN2VL_LOCAL_PATH" ]; then
    # Auto-detect: look for Qwen2-VL-2B-Instruct alongside the repo
    _qwen_candidates=(
        "$REPO_ROOT/models/Qwen2-VL-2B-Instruct"
    )
    for _c in "${_qwen_candidates[@]}"; do
        if [ -d "$_c" ]; then
            export QWEN2VL_LOCAL_PATH="$_c"
            break
        fi
    done
fi

# ----- Define which metrics to run based on EVAL_TYPE -----
RUN_AMPLITUDE=0
RUN_DNSMOS=0
RUN_AV_QUALITY=0
RUN_REWARD=0
RUN_AUDIO_IS_CLAP=0
RUN_LIP=0

case "$EVAL_TYPE" in
    eval)
        RUN_AMPLITUDE=1; RUN_DNSMOS=1; RUN_AV_QUALITY=1; RUN_REWARD=1; RUN_AUDIO_IS_CLAP=1; RUN_LIP=1
        ;;
    without_lip)
        RUN_AMPLITUDE=1; RUN_DNSMOS=1; RUN_AV_QUALITY=1; RUN_REWARD=1; RUN_AUDIO_IS_CLAP=1
        ;;
    lip_only)
        RUN_LIP=1
        ;;
    amp_only)
        RUN_AMPLITUDE=1; RUN_DNSMOS=1
        ;;
    video_only)
        RUN_REWARD=1
        ;;
    *)
        echo "Error: Invalid EVAL_TYPE: $EVAL_TYPE" >&2
        echo "Supported: eval / without_lip / lip_only / amp_only / video_only" >&2
        exit 1
        ;;
esac

# ----- Resolve step directories -----
resolve_step_dir() {
    local input_root="$1"
    local step="$2"
    if [ -d "$input_root/step_$step" ]; then
        echo "step_$step"
    elif [ -d "$input_root/step_$(printf "%06d" $step)" ]; then
        echo "step_$(printf "%06d" $step)"
    else
        echo ""
    fi
}

# ----- Resolve input root -----
if [ "$MODE" = "eval_only" ]; then
    INPUT_ROOT="${INPUT_DIR%/}"
else
    INPUT_ROOT="${CHECKPOINT_DIR%/}/${VIDEO_SAVE_PATH_SUBDIR_NAME}"
fi

# ===== Inference phase (infer+eval mode only) =====
if [ "$MODE" = "infer_eval" ]; then
    echo "========================================"
    echo "Phase 1: Model Inference"
    echo "========================================"
    echo "Checkpoint:      $CHECKPOINT_DIR"
    echo "Video subdir:    $VIDEO_SAVE_PATH_SUBDIR_NAME"
    echo "Prompt JSON:     $PROMPT_META_JSON"
    echo "Infer script:    $INFER_SCRIPT"
    echo "========================================"

    # Build inference command
    INFER_CMD="bash $INFER_SCRIPT"
    INFER_CMD+=" --checkpoint_dir $CHECKPOINT_DIR"
    INFER_CMD+=" --prompt_meta_json $PROMPT_META_JSON"
    INFER_CMD+=" --output_subdir $VIDEO_SAVE_PATH_SUBDIR_NAME"

    if [ -n "$VIDEO_SECOND" ]; then
        # Pass video_second as num_frames hint if the script supports it
        # (most inference scripts use --num_frames or derive from --video_second)
        INFER_CMD+=" --video_second $VIDEO_SECOND"
    fi

    if [ -n "$SPECIFIC_STEPS" ]; then
        INFER_CMD+=" --specific_steps $SPECIFIC_STEPS"
    fi

    # Append any extra args
    if [ -n "$INFER_EXTRA_ARGS" ]; then
        INFER_CMD+=" $INFER_EXTRA_ARGS"
    fi

    echo ""
    echo "Running inference command:"
    echo "$INFER_CMD"
    echo ""

    if eval "$INFER_CMD"; then
        echo ""
        echo "[OK] Inference completed successfully"
    else
        echo ""
        echo "[FAILED] Inference failed with exit code $?"
        echo "         Check inference logs above for details."
        exit 1
    fi

    echo ""
fi

# ===== Validate input directory =====
if [ ! -d "$INPUT_ROOT" ]; then
    echo "Error: Input directory does not exist: $INPUT_ROOT" >&2
    exit 1
fi

# ===== Build evaluation directory list =====
declare -a EVAL_DIRS  # each element is "step_dir/category_dir"
declare -a EVAL_STEPS

if [ -n "$SPECIFIC_STEPS" ]; then
    IFS=',' read -ra STEPS_LIST <<< "$SPECIFIC_STEPS"
else
    # Scan all step directories
    mapfile -t STEP_DIRS < <(ls -1 "$INPUT_ROOT" 2>/dev/null | grep -E '^step_[0-9]+' | sort)
    STEPS_LIST=()
    for step_dir in "${STEP_DIRS[@]}"; do
        step_num=$(echo "$step_dir" | sed -E 's/^step_([0-9]+).*$/\1/')
        if [[ "$step_num" =~ ^[0-9]+$ ]]; then
            STEPS_LIST+=("$step_num")
        fi
    done
fi

for step in "${STEPS_LIST[@]}"; do
    step=$(echo "$step" | xargs)
    STEP_DIR_NAME=$(resolve_step_dir "$INPUT_ROOT" "$step")
    if [ -z "$STEP_DIR_NAME" ]; then
        echo "Warning: step_$step directory not found, skipping"
        continue
    fi
    STEP_FULL_PATH="$INPUT_ROOT/$STEP_DIR_NAME"
    # Find category subdirectories (or use step dir directly if no categories)
    if [ -d "$STEP_FULL_PATH" ]; then
        has_categories=0
        for entry in "$STEP_FULL_PATH"/*/; do
            if [ -d "$entry" ] && ls "$entry"*.mp4 1>/dev/null 2>&1; then
                cat_name=$(basename "$entry")
                EVAL_DIRS+=("$STEP_DIR_NAME/$cat_name")
                has_categories=1
            fi
        done
        if [ $has_categories -eq 0 ]; then
            # No category subdirs, evaluate step dir directly
            EVAL_DIRS+=("$STEP_DIR_NAME")
        fi
        EVAL_STEPS+=("$STEP_DIR_NAME")
    fi
done

if [ ${#EVAL_DIRS[@]} -eq 0 ]; then
    echo "Error: No video directories found to evaluate" >&2
    exit 1
fi

# ===== Evaluation phase =====
echo "========================================"
if [ "$MODE" = "infer_eval" ]; then
    echo "Phase 2: Evaluation"
else
    echo "MOVA Evaluation Pipeline (eval-only mode)"
fi
echo "========================================"
if [ "$MODE" = "eval_only" ]; then
    echo "Input dir:      $INPUT_DIR"
else
    echo "Checkpoint:     $CHECKPOINT_DIR"
    echo "Video subdir:   $VIDEO_SAVE_PATH_SUBDIR_NAME"
fi
echo "Prompt JSON:    $PROMPT_META_JSON"
echo "Video seconds:  $VIDEO_SECOND"
echo "Eval type:      $EVAL_TYPE"
echo "Directories:    ${#EVAL_DIRS[@]}"
echo "========================================"

# ----- Helper: run a metric on a single directory -----
run_metric_on_dir() {
    local metric_name="$1"
    local python_cmd="$2"
    local script_path="$3"
    shift 3
    # remaining args are passed to the script

    if [ ! -f "$script_path" ]; then
        echo "  [SKIP] Script not found: $script_path"
        FAILED_METRICS="$FAILED_METRICS $metric_name(script_missing)"
        return 0
    fi

    echo "  Running: $metric_name"
    if $python_cmd "$script_path" "$@"; then
        echo "  [OK] $metric_name"
    else
        echo "  [FAILED] $metric_name"
        FAILED_METRICS="$FAILED_METRICS $metric_name"
    fi
}

# ----- Generate prompts.json for a directory -----
generate_prompts_json_for_dir() {
    local category_dir="$1"
    local prompt_meta_json="$2"
    local output_path="$category_dir/prompts.json"

    # Skip if already exists and resume mode
    if [ -n "$RESUME" ] && [ -f "$output_path" ]; then
        echo "  [RESUME] prompts.json already exists: $output_path"
        echo "$output_path"
        return 0
    fi

    # Generate flat prompts.json from nested prompt_meta_json
    # Redirect stdout to avoid mixing convert_prompts.py output with our return value
    python3 "$REPO_ROOT/scripts/convert_prompts.py" \
        --prompt_meta_json "$prompt_meta_json" \
        --video_dir "$category_dir" \
        --output "$output_path" >/dev/null || echo "  [WARN] Failed to generate prompts.json for $category_dir"

    if [ -f "$output_path" ]; then
        echo "$output_path"
    else
        echo ""
    fi
}

# ----- Run metrics on a single flat directory -----
evaluate_flat_directory() {
    local video_dir="$1"
    local prompts_json_path="$2"
    local video_second="$3"

    echo "Evaluating: $video_dir"

    # 1. Audio Amplitude & Loudness
    if [ "$RUN_AMPLITUDE" -eq 1 ]; then
        if [ -n "$RESUME" ] && [ -f "$video_dir/eval_audio_amplitude_results.json" ]; then
            echo "  [SKIP] Audio Amplitude (already done)"
        else
            run_metric_on_dir "Audio Amplitude & Loudness" "$PYTHON_AUDIO_AMPLITUDE" "$SCRIPT_AUDIO_AMPLITUDE" \
                -i "$video_dir"
            python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        fi
    fi

    # 2. DNSMOS
    if [ "$RUN_DNSMOS" -eq 1 ]; then
        if [ -n "$RESUME" ] && [ -f "$video_dir/eval_dnsmos_results.json" ]; then
            echo "  [SKIP] DNSMOS (already done)"
        else
            run_metric_on_dir "DNSMOS (P808 MOS)" "$PYTHON_DNSMOS" "$SCRIPT_DNSMOS" \
                -i "$video_dir"
            python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        fi
    fi

    # 3. AV Quality
    if [ "$RUN_AV_QUALITY" -eq 1 ]; then
        if [ -n "$RESUME" ] && [ -f "$video_dir/eval_av_quality_results.json" ]; then
            echo "  [SKIP] AV Quality (already done)"
        else
            # Subtract 0.2s from nominal duration to match original code's infer_duration_from_subdir_name logic
            # Original: "8s" subdir -> duration = 8.0 - 0.2 = 7.8
            local duration="${video_second:-$AV_QUALITY_DURATION}"
            if [ -n "$video_second" ]; then
                duration=$(python3 -c "print(float('$video_second') - 0.2)")
            fi
            run_metric_on_dir "AV Quality (DeSync, IB-Score, AV-Align)" "$PYTHON_AV_QUALITY" "$SCRIPT_AV_QUALITY" \
                -i "$video_dir" --duration "$duration" --batch_size "$AV_QUALITY_BATCH_SIZE"
            python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        fi
    fi

    # 4. VideoReward
    if [ "$RUN_REWARD" -eq 1 ]; then
        if [ -n "$RESUME" ] && [ -f "$video_dir/eval_video_reward_results.json" ]; then
            echo "  [SKIP] VideoReward (already done)"
        else
            if [ -n "$prompts_json_path" ] && [ -f "$prompts_json_path" ]; then
                run_metric_on_dir "VideoReward (VQ, MQ, TA)" "$PYTHON_VIDEO_REWARD" "$SCRIPT_VIDEO_REWARD" \
                    -i "$video_dir" --prompts_json "$prompts_json_path" --fps "$VIDEO_REWARD_FPS"
            else
                echo "  [SKIP] VideoReward (no prompts.json found)"
            fi
            python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        fi
    fi

    # 5. Audio IS + CLAP
    if [ "$RUN_AUDIO_IS_CLAP" -eq 1 ]; then
        if [ -n "$RESUME" ] && [ -f "$video_dir/eval_audio_is_clap_results.json" ]; then
            echo "  [SKIP] Audio IS + CLAP (already done)"
        else
            local clap_args=(-i "$video_dir")
            if [ -n "$prompts_json_path" ] && [ -f "$prompts_json_path" ]; then
                clap_args+=(--prompts_json "$prompts_json_path")
            fi
            run_metric_on_dir "Audio IS + CLAP" "$PYTHON_AUDIO_QUALITY" "$SCRIPT_AUDIO_QUALITY" "${clap_args[@]}"
            python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        fi
    fi

    # 6. Lip Sync
    if [ "$RUN_LIP" -eq 1 ]; then
        if [ -n "$RESUME" ] && [ -f "$video_dir/eval_lip_sync_results.json" ]; then
            echo "  [SKIP] Lip Sync (already done)"
        else
            run_metric_on_dir "Lip Sync (LSE-D, LSE-C)" "$PYTHON_LIP_QUALITY" "$SCRIPT_LIP_QUALITY" \
                -i "$video_dir"
            python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
        fi
    fi

    echo "  Done: $video_dir"
    echo ""
}

# ===== Run evaluation across all step/category directories =====
executed=0
for eval_dir in "${EVAL_DIRS[@]}"; do
    full_path="$INPUT_ROOT/$eval_dir"

    # Check for MAX_EXEC_COUNT
    if [ -n "$MAX_EXEC_COUNT" ] && [ "$executed" -ge "$MAX_EXEC_COUNT" ]; then
        echo "MAX_EXEC_COUNT reached, stopping"
        break
    fi

    # Generate prompts.json from prompt_meta_json if available
    local_prompts=""
    if [ -n "$PROMPT_META_JSON" ] && [ -f "$PROMPT_META_JSON" ]; then
        local_prompts=$(generate_prompts_json_for_dir "$full_path" "$PROMPT_META_JSON")
    fi

    echo ""
    echo "======== Evaluating: $eval_dir ========"
    evaluate_flat_directory "$full_path" "$local_prompts" "$VIDEO_SECOND"
    executed=$((executed+1))
done

echo ""
echo "========================================"
echo "Evaluation Complete"
echo "========================================"
if [ -n "$FAILED_METRICS" ]; then
    echo "Failed metrics:$FAILED_METRICS"
    exit 1
fi
