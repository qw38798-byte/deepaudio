#! /bin/bash
CUDA_VISIBLE_DEVICES=1 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=2. \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=gridformer \
    +optimizer=muon \
    +task=unimod \
    task.name=muon \
    logger=wandb \
    task.enable_compile=false \