#! /bin/bash
CUDA_VISIBLE_DEVICES=2 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=md+aug \
    +model=dynacodec \
    +optimizer=adam_small_lr \
    +task=codec \
    task.name=dynacodec_on_multi_domain+aug-lr \
    task.enable_compile=true \
