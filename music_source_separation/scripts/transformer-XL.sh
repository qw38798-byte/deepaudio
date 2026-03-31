#! /bin/bash
CUDA_VISIBLE_DEVICES=2 python ../train.py \
    +data_module=balanced_multi_domain \
    data_module.dataset.duration=10. \
    data_module.dataloader_config.batch_size=1 \
    +model=transformer-XL \
    +optimizer=adam_small_lr \
    +pl_module=mae_act \
    +pl_module.duration=10. \
    +pl_module.mask_ratio=0.5 \
    pl_module.name=transformer-XL \
    pl_module.enable_compile=true \