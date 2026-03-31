#! /bin/bash
CUDA_VISIBLE_DEVICES=2 HYDRA_FULL_ERROR=1 python ~/deepaudio/main/train.py \
    +data_module=music_source_separation \
    +model_or_dict=dynasep/spectral/baseline \
    +optimizer=adam_small_lr \
    +task=music_source_separation \
    task.name=dynasep_spectral_baseline \
    task.enable_compile=false \
    logger=wandb \