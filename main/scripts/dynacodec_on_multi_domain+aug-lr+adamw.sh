#! /bin/bash
CUDA_VISIBLE_DEVICES=4 python ../train.py \
    +data_module=md+aug \
    +model=dynacodec \
    +optimizer=adamw_small_lr \
    +task=codec \
    task.name=dynacodec_on_multi_domain+aug-lr+adamw \
    task.enable_compile=true \
