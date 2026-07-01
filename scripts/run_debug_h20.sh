#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

DIFFSYNTH_ROOT="${DIFFSYNTH_ROOT:-DiffSynth-Studio}"
PROCESSED_DIR="${PROCESSED_DIR:-data/processed_h20_debug}"
WAN22_CHECKPOINT_DIR="${WAN22_CHECKPOINT_DIR:-models/Wan2.2-TI2V-5B}"
WAN22_T5_SPILL="${WAN22_T5_SPILL:-/root/wan22_spill/models_t5_umt5-xxl-enc-bf16.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/debug_h20_rank32}"
NUM_FRAMES="${NUM_FRAMES:-73}"
DATASET_REPEAT="${DATASET_REPEAT:-1}"
SAVE_STEPS="${SAVE_STEPS:-4}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
STDOUT_LOG_PATH="${STDOUT_LOG_PATH:-logs/debug_h20_rank32_${RUN_ID}.log}"
METRICS_LOG_PATH="${METRICS_LOG_PATH:-logs/debug_h20_rank32_${RUN_ID}.metrics.jsonl}"
METRICS_LOG_INTERVAL="${METRICS_LOG_INTERVAL:-1}"
export PYTHONPATH="${DIFFSYNTH_ROOT}:${PYTHONPATH:-}"

mkdir -p logs "${OUTPUT_DIR}" "${WAN22_CHECKPOINT_DIR}"

if [[ -f "${WAN22_T5_SPILL}" && ! -e "${WAN22_CHECKPOINT_DIR}/models_t5_umt5-xxl-enc-bf16.pth" ]]; then
  ln -s "${WAN22_T5_SPILL}" "${WAN22_CHECKPOINT_DIR}/models_t5_umt5-xxl-enc-bf16.pth"
fi

MODEL_PATHS_JSON="$(python scripts/resolve_wan22_model_paths.py "${WAN22_CHECKPOINT_DIR}")"

train_args=(
  "${DIFFSYNTH_ROOT}/examples/wanvideo/model_training/train.py"
  --dataset_base_path "${PROCESSED_DIR}"
  --dataset_metadata_path "${PROCESSED_DIR}/metadata.csv"
  --data_file_keys video
  --height 512
  --width 768
  --num_frames "${NUM_FRAMES}"
  --dataset_repeat "${DATASET_REPEAT}"
  --dataset_num_workers 2
  --model_paths "${MODEL_PATHS_JSON}"
  --learning_rate 1e-4
  --weight_decay 0.01
  --num_epochs 1
  --save_steps "${SAVE_STEPS}"
  --gradient_accumulation_steps 1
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

for tokenizer_candidate in \
  "${WAN22_CHECKPOINT_DIR}/google/umt5-xxl" \
  "${WAN22_CHECKPOINT_DIR}/umt5-xxl" \
  "${WAN22_CHECKPOINT_DIR}/tokenizer"; do
  if [[ -d "${tokenizer_candidate}" ]]; then
    train_args+=(--tokenizer_path "${tokenizer_candidate}")
    break
  fi
done

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "PROCESSED_DIR=${PROCESSED_DIR}"
echo "WAN22_CHECKPOINT_DIR=${WAN22_CHECKPOINT_DIR}"
echo "WAN22_T5_SPILL=${WAN22_T5_SPILL}"
echo "NUM_FRAMES=${NUM_FRAMES}"
echo "METRICS_LOG_PATH=${METRICS_LOG_PATH}"

accelerate launch \
  --num_processes 1 \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  "${train_args[@]}" \
  2>&1 | tee "${STDOUT_LOG_PATH}"
