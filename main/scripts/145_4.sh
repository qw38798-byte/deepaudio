#! /bin/bash
CUDA_VISIBLE_DEVICES=4 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=4. \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=gridformer \
    +model_or_dict.modulation_type=hyper \
    +optimizer=adamw \
    +task=unimod \
    task.name=hyper_mod \
    task.enable_compile=false \
    logger=wandb
