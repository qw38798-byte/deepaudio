#! /bin/bash
CUDA_VISIBLE_DEVICES=5 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=md+aug \
    +model=dynacodec \
    +optimizer=adam \
    +task=codec \
    task.name=finetune_dynacodec_on_multi_domain+aug \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/model/dynacodec/adam.ckpt