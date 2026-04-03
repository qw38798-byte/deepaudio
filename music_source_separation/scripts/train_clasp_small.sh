#! /bin/bash
CUDA_VISIBLE_DEVICES=0 HYDRA_FULL_ERROR=1 python ../train.py \
    data_module=musdb_hq \
    model=clasp/small \
    task=music_source_separation \
    experiment.name=clasp_small \
    task.loss_preset=dynasep \
    task.enable_compile=false \
    data_module.dataloader_config.batch_size=2 \
    data_module.train_dataset.duration=10. \
    data_module.val_dataset.duration=10. \
    logger=wandb
