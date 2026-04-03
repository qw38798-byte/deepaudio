import torch
from torch import nn

from deepaudio.model.helper import ModelLoader
from deepaudio.protocol.model import Model

from .module import LightningModule


def exists(val):
    return val is not None


class LightningModuleAdapter(LightningModule):
    model: Model
    def __init__(
        self,
        model: Model = None,
        checkpoint_path: str | None = None,
        enable_compile: bool = False,
        **lightning_module_kwargs,
    ):
        super().__init__(**lightning_module_kwargs)
        self.save_hyperparameters('checkpoint_path', ignore='model')

        load_model_result = ModelLoader.load_model(model, checkpoint_or_path=checkpoint_path)
        self.model = load_model_result.model
        self.log_load_model_result(load_model_result)
        self.enable_compile = enable_compile
        self._compiled = False

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def configure_model(self):
        if self.enable_compile and not self._compiled:
            self.model = torch.compile(self.model)
            self._compiled = True

    def configure_optimizers(self):
        optimizer = self.create_optimizer(self.model.parameters())
        scheduler = self.create_scheduler(optimizer)
        return self.build_optimizer_config(optimizer, scheduler, name="adapter")

    @staticmethod
    def freeze_model(model: nn.Module):
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
# EOF
