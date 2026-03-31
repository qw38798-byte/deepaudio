#! /bin/bash
CUDA_VISIBLE_DEVICES=4 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=10. \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=editformer \
    +model_or_dict.num_decoder_layers=4 \
    +optimizer=adam_small_lr \
    +pl_module=editformer \
    pl_module.name=editformer+AR \
    +pl_module.phases=[autoregressive] \
    # pl_module.enable_compile=false \
