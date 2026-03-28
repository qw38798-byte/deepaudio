#! /bin/bash
CUDA_VISIBLE_DEVICES=1 python ../train.py \
    +data_module=bmd+aug \
    +data_module.dataset.steps_per_epoch=500000 \
    +model=dynacodec_small \
    +optimizer=adam_small_lr \
    +task=codec \
    task.name=dynacodec_small \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/new_workspace/codec/dynacodec_small.ckpt