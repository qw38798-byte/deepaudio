from torch import Tensor

from .abc import CodecABC


class Codec(CodecABC):
    def training_step(self, batch, *_):
        waveform = batch
        return self._step(waveform, use_logger=True)

    def _step(self, waveform: Tensor, use_logger: bool):
        encode_output = self.model.encode(waveform)
        fake = self.model.decode(encode_output.z)
        loss, loss_dict = self.criterion.forward(fake, waveform[..., :fake.size(-1)])

        if use_logger:
            self.log_dict(loss_dict, prefix="loss")
            self.log_dict(self.criterion.all_monitors, prefix="monitors")
            self.log("loss/total", loss, prog_bar=True)

        return {
            "loss": loss,
            "real": waveform,
            "fake": fake,
            "indices": encode_output.indices
        }

    def forward(self, waveform: Tensor, *args, **kwargs):
        return self.model(waveform)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            self.plot_outputs(outputs)
            self.plot_outputs(
                self._step(self.example_input_array.to(self.device), use_logger=False),
                desc="example"
            )
