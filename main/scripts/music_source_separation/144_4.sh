#! /bin/bash
CUDA_VISIBLE_DEVICES=4 HYDRA_FULL_ERROR=1 python ~/deepaudio/main/train.py \
    +data_module=music_source_separation \
    +model_or_dict=dynasep/temporal/dyna_conv_L \
    +optimizer=adam_small_lr \
    +task=music_source_separation \
    task.name=dynasep_temporal_dyna_conv_L \
    logger=wandb