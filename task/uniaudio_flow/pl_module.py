from deepaudio.pl_module.abc import LightningModuleAdapter


class UniAudioFlow(LightningModuleAdapter):
    def __init__(
        self,
        model_or_dict = None,
        checkpoint_path = None,
        enable_compile = False,
        **base_kwargs
    ):
        super().__init__(model_or_dict, checkpoint_path, enable_compile, **base_kwargs)

    def training_step(self, *args, **kwargs):
        return super().training_step(*args, **kwargs)