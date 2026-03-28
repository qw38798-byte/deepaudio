#! /bin/bash
CUDA_VISIBLE_DEVICES=6 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=2. \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=gridformer \
    model_or_dict.expansion_rate=null \
    +optimizer=adamw \
    +task=unimod \
    task.name=-hc \
    logger=wandb \
    task.enable_compile=false \