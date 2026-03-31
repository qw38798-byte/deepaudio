#! /bin/bash
CUDA_VISIBLE_DEVICES=7 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=4. \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=gridformer \
    +optimizer=muon \
    +task=unimod \
    task.name=MUON \
    task.enable_compile=false \
    logger=wandb
