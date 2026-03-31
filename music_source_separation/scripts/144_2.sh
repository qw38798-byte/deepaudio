#! /bin/bash
CUDA_VISIBLE_DEVICES=2 python ../train.py \
    +data_module=bmd+aug \
    +model=dynacodec_tiny \
    +data_module.dataset.steps_per_epoch=500000 \
    +optimizer=adam_small_lr \
    +task=codec \
    task.name=dynacodec_tiny \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/new_workspace/codec/dynacodec_tiny.ckpt