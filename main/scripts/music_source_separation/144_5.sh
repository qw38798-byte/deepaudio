#! /bin/bash
CUDA_VISIBLE_DEVICES=5 HYDRA_FULL_ERROR=1 python ~/deepaudio/main/train.py \
    +data_module=music_source_separation \
    +model_or_dict=dynasep/temporal/dyna_conv_L \
    model_or_dict.skip_connection=concat \
    +optimizer=adam_small_lr \
    +task=music_source_separation \
    task.name=dynasep_temporal_dyna_conv_L_concat \
    logger=wandb