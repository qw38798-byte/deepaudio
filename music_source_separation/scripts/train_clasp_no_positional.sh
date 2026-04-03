#! /bin/bash
CUDA_VISIBLE_DEVICES=0 HYDRA_FULL_ERROR=1 python ../train.py \
    data_module=musdb_hq \
    model=clasp/no_positional \
    task=music_source_separation \
    experiment.name=clasp_no_positional \
    task.loss_preset=dynasep \
    task.enable_compile=false \
    data_module.dataloader_config.batch_size=1 \
    data_module.train_dataset.duration=10. \
    data_module.val_dataset.duration=10. \
    logger=wandb
