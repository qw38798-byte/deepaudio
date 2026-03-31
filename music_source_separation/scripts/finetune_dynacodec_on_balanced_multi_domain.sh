#! /bin/bash
CUDA_VISIBLE_DEVICES=6 python ../train.py \
    +data_module=balanced_multi_domain \
    +model=dynacodec \
    +optimizer=adam \
    +task=codec \
    task.name=finetune_dynacodec_on_balanced_multi_domain \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/model/dynacodec/adam.ckpt