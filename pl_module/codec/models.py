from torch import Tensor

from deepaudio.model.protocol import Codec
from deepaudio.pl_module.utils import BasePLM, BaseGAN, BatchLayout
from deepaudio.pl_module.utils.batch_processor.audio import AudioBatchProcessor

from .mixin import CodecMixin


class CodecPLM(CodecMixin, BasePLM):
    model: Codec

    def default_batch_processor(self):
        return AudioBatchProcessor(
            origin_batch_type=BatchLayout.ANONYMOUS,
            target_batch_type=BatchLayout.ANONYMOUS,
        )

    def training_step(self, batch):
        batch_dict = self.batch_processor(batch)

        waveform = batch_dict["waveform"]
        encode_output = self.model.encode(waveform)
        fake = self.model.decode(encode_output.z)
        loss, loss_dict = self.criterion.forward(fake, waveform[..., :fake.size(-1)])

        self.log_dict(loss_dict, prefix="loss")
        self.log_dict(self.criterion.all_monitors, prefix="criterion")

        self.log("loss", loss, prog_bar=True)

        return {
            "loss": loss,
            "real": waveform,
            "fake": fake,
            "indices": encode_output.indices
        }

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            self.plot_outputs(outputs)


class CodecGAN(CodecMixin, BaseGAN):
    model: Codec
    def __init__(self, *args, D_steps_per_G: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        assert D_steps_per_G > 0
        self.D_steps_per_G = D_steps_per_G

    def default_batch_processor(self):
        return AudioBatchProcessor(
            origin_batch_type=BatchLayout.ANONYMOUS,
            target_batch_type=BatchLayout.ANONYMOUS,
        )

    def genarator_step(self, real: Tensor):
        opt_G = self.optimizers()[0]
        scheduler_G = self.lr_schedulers()[0]
        self.toggle_optimizer(opt_G)

        encode_output = self.model.encode(real)
        fake = self.model.decode(encode_output.z)
        fake.requires_grad_(True)

        adv_loss, adv_loss_dict = self.gan.generator_loss(fake, real[..., :fake.size(-1)])
        rec_loss, rec_loss_dict = self.criterion.forward(fake, real[..., :fake.size(-1)])

        self.log_dict(rec_loss_dict | adv_loss_dict, prefix="loss")
        self.log_dict(self.criterion.monitor, prefix="criterion")

        loss = rec_loss + adv_loss

        opt_G.zero_grad()
        self.manual_backward(loss)
        opt_G.step()
        self.lr_scheduler_step(scheduler_G, None)

        self.untoggle_optimizer(opt_G)
        return fake, encode_output.indices

    def discriminator_step(self, real: Tensor):
        opt_D = self.optimizers()[1]
        scheduler_D = self.lr_schedulers()[1]

        self.toggle_optimizer(opt_D)

        encode_output = self.model.encode(real)
        fake = self.model.decode(encode_output.z)

        loss, loss_dict = self.gan.discriminator_loss(fake, real[..., :fake.size(-1)])

        self.log_dict(loss_dict, prefix="loss")

        opt_D.zero_grad()
        self.manual_backward(loss)
        opt_D.step()
        self.lr_scheduler_step(scheduler_D, None)

        self.untoggle_optimizer(opt_D)
        return fake, encode_output.indices

    def training_step(self, batch):
        batch_dict = self.batch_processor(batch)
        real = batch_dict["waveform"]

        if (self.global_step + 1) % self.D_steps_per_G == 0:
            fake, indices = self.genarator_step(real)
        else:
            fake, indices = self.discriminator_step(real)

        return {
            "real": real,
            "fake": fake,
            "indices": indices
        }

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == (1 + self.D_steps_per_G):
            self.plot_outputs(outputs)
# EOF