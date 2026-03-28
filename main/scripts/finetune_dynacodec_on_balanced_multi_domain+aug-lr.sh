#! /bin/bash
CUDA_VISIBLE_DEVICES=3 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=bmd+aug \
    +model=dynacodec \
    +optimizer=adam_small_lr \
    +task=codec \
    task.name=finetune_dynacodec_on_balanced_multi_domain+aug-lr \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/model/dynacodec/adam.ckpt