#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs outputs/debug_a800_rank32

accelerate launch \
  --num_processes 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  DiffSynth-Studio/examples/wanvideo/model_training/train.py \
  --dataset_base_path data/processed \
  --dataset_metadata_path data/processed/metadata.csv \
  --data_file_keys video \
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 1 \
  --dataset_num_workers 2 \
  --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --learning_rate 1e-4 \
  --weight_decay 0.01 \
  --num_epochs 1 \
  --save_steps 50 \
  --gradient_accumulation_steps 2 \
  --use_gradient_checkpointing \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "outputs/debug_a800_rank32" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --extra_inputs "input_image" \
  2>&1 | tee "logs/debug_a800_rank32_$(date +%Y%m%d_%H%M%S).log"
