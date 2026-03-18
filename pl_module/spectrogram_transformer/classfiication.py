from typing import Literal
from torch import nn

from deepaudio.loss.asymmetric import AsymmetricLoss
from deepaudio.module.projector import Projector
from deepaudio.evaluator import MultiLabelEvaluator

from .base import ASTBase


class AST(ASTBase):
    def init_ast(
        self,
        num_classes: int,
        multi_label: bool = False,
        **ast_kwargs
    ):
        super().init_ast(**ast_kwargs)

        self.output_head = Projector.from_kwargs(
            in_features=self.hidden_size,
            out_features=num_classes,
        )

        self.multi_label = multi_label

        if self.multi_label:
            self.loss_fn = AsymmetricLoss()
            self.evaluator = MultiLabelEvaluator(num_classes=num_classes)
        else:
            self.loss_fn = nn.CrossEntropyLoss()

    def _step(
        self,
        batch,
        stage: Literal["train", "val"] = "train",
    ):
        waveform, label = batch

        hidden_state, grid_shape = self.forward(waveform) # B T D

        vector = hidden_state.mean(dim=1) # B D

        logits = self.output_head.forward(vector) # B C

        loss = self.loss_fn(logits, label.to(dtype=logits.dtype))

        self.log(f"{stage}/loss", loss, prog_bar=True)

        if self.multi_label:
            threshold_metrics = self.evaluator.forward(logits, label)
            self.log_dict(threshold_metrics)
            if stage == "val":
                self.evaluator.mAP.update(logits, label)
        else:
            predict = logits.argmax(dim=-1)
            accuracy = (predict == label).sum() / len(label)
            self.log(f"{stage}/accuracy", accuracy, prog_bar=True)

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
        if self.multi_label:
            self.log("mAP", self.evaluator.mAP.compute(), prog_bar=True)
            self.evaluator.mAP.reset()
#