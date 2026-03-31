#! /bin/bash
CUDA_VISIBLE_DEVICES=6 HYDRA_FULL_ERROR=1 python ~/deepaudio/main/train.py \
    +data_module=music_source_separation \
    +model_or_dict=dynasep/spectral/baseline \
    model_or_dict.output_format=magnitude_mask_phase_residual \
    +optimizer=adam_small_lr \
    +task=music_source_separation \
    task.name=dynasep_spectral_magnitude_mask_phase_residual \
    logger=wandb \