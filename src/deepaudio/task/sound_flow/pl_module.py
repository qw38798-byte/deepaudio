import warnings
from dataclasses import asdict, is_dataclass

from torch import Tensor
from lightning import pytorch as pl

from deepaudio.protocol.model import Codec, LLM, FlowModel
from deepaudio.protocol.optim import OptimizerConfig, SchedulerConfig, OptimizerType, SchedulerType
from deepaudio.protocol.lightning import CallbackType
from deepaudio.optim.optimizer import OptimizerConfigRegistry
from deepaudio.optim.scheduler import SchedulerConfigRegistry, SequentialSchedulerConfig
from deepaudio.model.helper import LoadModelResult
from deepaudio.lightning import LightningModule
from deepaudio.framework.flow_matching import ContinuousFlowMatching

from deepaudio.lightning.mixin import CallbackMixin, OptimMixin, LogMixin

from .generator import Generator


class SoundFlow(LightningModule):
# Reinforced Autoregressive Flow for Audio generation with Text/reference
    def __init__(
        self,
        text_model: LLM,
        audio_model: Codec,
        flow_model,
        max_length: int = 1000,
        **lightning_kwargs
    ):
        super().__init__(**lightning_kwargs)

        self.generator = Generator(
            hidden_size=audio_model.hidden_size,
            max_length=1000,
        )

        self.text_model = text_model
        self.audio_model = audio_model
        self.freeze_module(self.text_model)
        self.freeze_module(self.audio_model)

        self.flow_model = flow_model

        self.flow_matching = ContinuousFlowMatching()

    def generation_step(self, batch, *_):
        audio, text = batch

        encode_output = self.audio_model.encode(audio)

        z_0 = self.generator.generate(
            text=text,
            text_model=self.text_model,
        )
