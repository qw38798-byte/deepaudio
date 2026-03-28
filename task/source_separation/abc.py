from typing import TYPE_CHECKING, Literal

from deepaudio.utils.helper import AudioHelper
from deepaudio.loss.reconstruction import RecLoss, PresetType
from deepaudio.pl_module.abc import LightningModuleAdapter


if TYPE_CHECKING:
    from deepaudio.protocol.model import Separator
    from deepaudio.protocol.loss import MultipleLoss


class SourceSeparation(LightningModuleAdapter):
    model: Separator
    loss_fn: MultipleLoss
    def __init__(
        self,
        preset_loss: PresetType = PresetType.DYNASEP,
        **lightning_module_kwargs
    ):
        super().__init__(**lightning_module_kwargs)

        self.audio_helper = AudioHelper()
        self.loss_fn = RecLoss.from_preset(preset_loss)

    def example_input_array(self):
        return self.audio_helper.example_input_array

    def training_step(self, batch, _):
        mixture, named_waveforms = batch

        predicted_waveforms = self.model.forward(mixture)
        total_loss = 0

        for source_name, predicted in predicted_waveforms.items():
            loss, loss_dict = self.loss_fn.forward(predicted, named_waveforms[source_name])
            total_loss += loss
            self.log_dict(loss_dict, prefix=source_name)

        return total_loss
# EOF