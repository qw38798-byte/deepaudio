#! /bin/bash
CUDA_VISIBLE_DEVICES=4 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=bmd+aug \
    +model=dynacodec \
    +optimizer=adam \
    +task=codec \
    task.name=finetune_dynacodec_on_balanced_multi_domain+aug \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/model/dynacodec/adam.ckpt