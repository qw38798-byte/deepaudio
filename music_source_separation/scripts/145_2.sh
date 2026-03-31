#! /bin/bash
CUDA_VISIBLE_DEVICES=2 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=2. \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=gridformer \
    model_or_dict.num_deep_embeddings=null \
    +optimizer=adamw \
    +task=unimod \
    task.name=-deep_embed \
    logger=wandb \
    task.enable_compile=false \