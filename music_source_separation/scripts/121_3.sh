#! /bin/bash
CUDA_VISIBLE_DEVICES=3 python ../train.py \
    +data_module=text_guided \
    data_module.dataset.duration=10. \
    data_module.dataset.num_channels=1 \
    data_module.dataloader_config.batch_size=1 \
    +model_or_dict=editformer \
    +model_or_dict.num_decoder_layers=4 \
    +model_or_dict.modulation_type=hyper \
    +model_or_dict.modulation_kwargs.num_experts=8 \
    +optimizer=adam_small_lr \
    +pl_module=editformer_dac \
    pl_module.name=editformer_dac+hyper+SUP \
    +model_or_dict.modulation_kwargs.use_attention=true \
