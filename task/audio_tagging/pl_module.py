from typing import Literal

from torch import Tensor

from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.module.projector import Projector
from deepaudio.loss.asymmetric import AsymmetricLoss
from deepaudio.evaluator import MultiLabelEvaluator

from .protocol import Model


DEBUG = True


def _print(*args, **kwargs):
    if DEBUG:
        print(*args, **kwargs)


class AudioTagging(LightningModuleAdapter):
    model: Model
    def __init__(
        self,
        num_classes: int,
        is_pretrained: bool = True,
        learning_rate_factor: float = 0.1,
        *,
        subdir: str = "audio_tagging",
        **lightning_kwargs
    ):
        super().__init__(subdir=subdir, **lightning_kwargs)

        self.output_head = Projector.from_kwargs(
            in_features=self.hidden_size,
            out_features=num_classes,
        )

        self.loss_fn = AsymmetricLoss()
        self.evaluator = MultiLabelEvaluator(num_classes=num_classes)

    def _step(self, batch, stage: Literal["train", "val"] = "train"):
        waveform, label = batch
        waveform: Tensor
        label: Tensor

        hidden_state = self.model.forward(waveform) # B T D
        if isinstance(hidden_state, tuple):
            hidden_state, *_ = hidden_state

        vector = hidden_state.mean(dim=1) # B D

        logits = self.output_head.forward(vector) # B C

        loss = self.loss_fn(logits, label.to(dtype=logits.dtype))

        self.log(f"{stage}/loss", loss, prog_bar=True)

        match stage:
            case "train":
                batch_metrics = self.evaluator.forward(logits, label)
                self.log_dict(batch_metrics)
            case "val":
                self.evaluator.update(logits, label)

        return {
            "loss": loss,
            "label": label,
            "logits": logits
        }

    def training_step(self, batch, *_):
        return self._step(batch, stage="train")

    def validation_step(self, batch, *_):
        return self._step(batch, stage="val")

    def on_validation_epoch_end(self):
        self.log_dict(self.evaluator.compute(), prog_bar=True)

    @property
    def hidden_size(self):
        return self.model.hidden_size
# EOF

