from deepaudio.lightning import LightningModule


class RAFT(LightningModule):
# Reinforced Autoregressive Flow for Audio generation with Text/reference
    def __init__(
        self,
        tiny_overfit = False,
        callback_types = ...,
        optimizer_config = None,
        scheduler_config = None
    ):
        super().__init__(
            tiny_overfit,
            callback_types,
            optimizer_config,
            scheduler_config
        )