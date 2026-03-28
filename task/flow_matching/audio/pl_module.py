from typing import Literal, List

import torch
from torch import Tensor
from matplotlib import cm, pyplot as plt
from matplotlib.axes import Axes
from lightning.pytorch.utilities import rank_zero_only

from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.utils.helper import AudioHelper, LanguageHelper, CodecHelper, CodecType, LlmType
from deepaudio.protocol.module.vector_quantizer import EncodeOutput as VQEncodeOutput
from deepaudio.framework.flow_matching import ContinuousFlowMatching

from .model import FlowMatchingTransformer


class AudioLatentFlowMatching(LightningModuleAdapter):
    model: FlowMatchingTransformer
    def __init__(
        self,
        codec_type: CodecType = CodecType.DYNA,
        language_model_type: LlmType = LlmType.BERT,
        domain: Literal["codes", "latents"] = "codes",
        flow_matching_type: Literal["discrete", "continuous"] = "continuous",
        subdir="AudioLFM",
        **kwargs
    ):
        super().__init__(subdir=subdir, **kwargs)
        self.save_hyperparameters(ignore=list(kwargs.keys()))

        self.audio_helper = AudioHelper()
        self.codec_helper = CodecHelper(codec_type)
        self.language_helper = LanguageHelper(language_model_type)
        self.domain = domain

        self.flow_matching_type: Literal["discrete", "continuous"] = flow_matching_type
        match self.flow_matching_type:
            case "continuous":
                self.flow_matching = ContinuousFlowMatching()

    def _parse_codec_output(self, input_codec_output: VQEncodeOutput, target_codec_output: VQEncodeOutput):
        match self.domain:
            case "codes":
                x_0 = input_codec_output.codes
                x_1 = target_codec_output.codes
            case "latents":
                x_0 = input_codec_output.latents
                x_1 = target_codec_output.latents
        return x_0, x_1

    def training_step(self, batch, *args, **kwargs):
        input_waveform, natural_prompt, target_waveform = batch

        with torch.no_grad():
            input_codec_output = self.codec_helper.encode(input_waveform)
            indices = input_codec_output.indices
            prompt = self.language_helper.parse(natural_prompt, self.device)
            target_codec_output = self.codec_helper.encode(target_waveform)

        match self.flow_matching_type:
            case "continuous":
                x_0, x_1 = self._parse_codec_output(input_codec_output, target_codec_output)
                x_0 = self.codec_helper.parse_codes_or_latents(x_0)
                x_0 = self.create_x_0(x_0)
                x_1 = self.codec_helper.parse_codes_or_latents(x_1)

        loss = self.flow_matching.compute_loss(
            self.model,
            x_1=x_1,
            x_0=x_0,
            prompt=prompt,
            indices=indices,
        )

        self.log("loss", loss, prog_bar=True)
        return {
            "loss": loss,
            "x_0": x_0,
            "x_1": x_1,
            "prompt": prompt,
            "indices": indices
        }

    def create_x_0(self, x_1: Tensor):
        return x_1 + torch.randn_like(x_1)

    @rank_zero_only
    def plot_outputs(self, outputs):
        x_0 = outputs["x_0"][:1]
        prompt = outputs["prompt"][:1]
        indices = outputs["indices"][:1]
        ncols = 11
        T = torch.linspace(0, 1, ncols).to(self.device)

        sol = self.flow_matching.sample(
            self.model,
            x_0=x_0,
            time_grid=T,
            prompt=prompt,
            indices=indices,
        ) # T b t (k d)

        if self.domain == "latents":
            sol = self.codec_helper.latents_to_codes(sol)

        fig, axes = plt.subplots(1, ncols + 1, figsize=(20,20))
        axes: List[Axes]

        for i in range(ncols):
            self.codec_helper

            axes[i].imshow(sol[i][0].cpu().mT) # d t
            axes[i].axis('off')
            axes[i].set_title('t= %.2f' % (T[i]))

        axes[ncols].imshow(outputs["x_1"][0].cpu().mT)
        axes[ncols].axis('off')
        axes[ncols].set_title('GT')
        plt.tight_layout()
        return fig
# EOF