#! /bin/bash
CUDA_VISIBLE_DEVICES=3 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=10. \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=editformer \
    +model_or_dict.num_decoder_layers=4 \
    +optimizer=muon \
    +pl_module=editformer \
    pl_module.name=editformer+AR+MUON \
    +pl_module.phases=[autoregressive] \
    pl_module.enable_compile=false \
