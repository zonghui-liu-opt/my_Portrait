#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs outputs/smoke_rank32

accelerate launch \
  --num_processes 4 \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  DiffSynth-Studio/examples/wanvideo/model_training/train.py \
  --dataset_base_path data/processed \
  --dataset_metadata_path data/processed/metadata.csv \
  --data_file_keys video \
  --num_frames 73 \
  --dataset_repeat 34 \
  --dataset_num_workers 4 \
  --model_id_with_origin_paths "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --learning_rate 1e-4 \
  --weight_decay 0.01 \
  --num_epochs 1 \
  --save_steps 200 \
  --gradient_accumulation_steps 4 \
  --use_gradient_checkpointing \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "outputs/smoke_rank32" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --extra_inputs "input_image" \
  2>&1 | tee "logs/smoke_rank32_$(date +%Y%m%d_%H%M%S).log"
