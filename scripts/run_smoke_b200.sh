#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

RAW_METADATA_PATH="${RAW_METADATA_PATH:-/srv/workspace/Kirin_AI_Workspace/TMG_II/c00946193/Project/DataSet/人像分类/大头照_video_matched.json}"
WAN22_CHECKPOINT_DIR="${WAN22_CHECKPOINT_DIR:-/srv/workspace/Kirin_AI_Workspace/TMG_I/l00832862/shared_checkpoints/Wan2.2-TI2V-5B}"
PROCESSED_DIR="${PROCESSED_DIR:-data/processed}"
PREPARE_LIMIT="${PREPARE_LIMIT:-120}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/smoke_rank32}"
DIFFSYNTH_ROOT="${DIFFSYNTH_ROOT:-DiffSynth-Studio}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
STDOUT_LOG_PATH="${STDOUT_LOG_PATH:-logs/smoke_rank32_${RUN_ID}.log}"
METRICS_LOG_PATH="${METRICS_LOG_PATH:-logs/smoke_rank32_${RUN_ID}.metrics.jsonl}"
METRICS_LOG_INTERVAL="${METRICS_LOG_INTERVAL:-1}"
export PYTHONPATH="${DIFFSYNTH_ROOT}:${PYTHONPATH:-}"

mkdir -p logs "${OUTPUT_DIR}"

if [[ ! -f "${PROCESSED_DIR}/metadata.csv" ]]; then
  prepare_args=(
    --metadata "${RAW_METADATA_PATH}"
    --output-dir "${PROCESSED_DIR}"
    --overwrite
  )
  if [[ -n "${PREPARE_LIMIT}" ]]; then
    prepare_args+=(--limit "${PREPARE_LIMIT}")
  fi
  python scripts/prepare_data.py "${prepare_args[@]}"
fi

MODEL_PATHS_JSON="$(python scripts/resolve_wan22_model_paths.py "${WAN22_CHECKPOINT_DIR}")"
train_args=(
  "${DIFFSYNTH_ROOT}/examples/wanvideo/model_training/train.py"
  --dataset_base_path "${PROCESSED_DIR}"
  --dataset_metadata_path "${PROCESSED_DIR}/metadata.csv"
  --data_file_keys video
  --num_frames 73
  --dataset_repeat 34
  --dataset_num_workers 4
  --model_paths "${MODEL_PATHS_JSON}"
  --learning_rate 1e-4
  --weight_decay 0.01
  --num_epochs 1
  --save_steps 200
  --gradient_accumulation_steps 4
  --use_gradient_checkpointing
  --remove_prefix_in_ckpt "pipe.dit."
  --output_path "${OUTPUT_DIR}"
  --lora_base_model "dit"
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2"
  --lora_rank 32
  --extra_inputs "input_image"
  --metrics_log_path "${METRICS_LOG_PATH}"
  --metrics_log_interval "${METRICS_LOG_INTERVAL}"
)

tokenizer_candidates=()
if [[ -n "${WAN22_TOKENIZER_PATH:-}" ]]; then
  tokenizer_candidates+=("${WAN22_TOKENIZER_PATH}")
fi
tokenizer_candidates+=(
  "${WAN22_CHECKPOINT_DIR}/google/umt5-xxl"
  "${WAN22_CHECKPOINT_DIR}/umt5-xxl"
  "${WAN22_CHECKPOINT_DIR}/tokenizer"
)
for tokenizer_candidate in "${tokenizer_candidates[@]}"; do
  if [[ -d "${tokenizer_candidate}" ]]; then
    train_args+=(--tokenizer_path "${tokenizer_candidate}")
    break
  fi
done

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "RAW_METADATA_PATH=${RAW_METADATA_PATH}"
echo "WAN22_CHECKPOINT_DIR=${WAN22_CHECKPOINT_DIR}"
echo "PROCESSED_DIR=${PROCESSED_DIR}"
echo "METRICS_LOG_PATH=${METRICS_LOG_PATH}"

accelerate launch \
  --num_processes 1 \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  "${train_args[@]}" \
  2>&1 | tee "${STDOUT_LOG_PATH}"
