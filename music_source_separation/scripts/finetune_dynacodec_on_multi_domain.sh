#! /bin/bash
CUDA_VISIBLE_DEVICES=7 python ../train.py \
    +data_module=multi_domain \
    +model=dynacodec \
    +optimizer=adam \
    +task=codec \
    task.name=finetune_dynacodec_on_multi_domain \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/model/dynacodec/adam.ckpt