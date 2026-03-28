#! /bin/bash
NCCL_P2P_DISABLE=1 HYDRA_FULL_ERROR=1 python ../train.py \
    +data_module=bmd+aug \
    data_module.dataset.duration=4. \
    +model_or_dict=dynacodec_small \
    +optimizer=adam_small_lr \
    +task=codec \
    task.name=dynacodec_small \
    task.enable_compile=true \
    +task.checkpoint_path=/mnt/pami201/zhuyin/new_workspace/Codec/dynacodec_small.ckpt \
    logger=wandb