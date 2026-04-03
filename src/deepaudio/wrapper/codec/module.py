from typing import  Dict

import torch
from torch import Tensor
from matplotlib import pyplot as plt

from deepaudio.utils.helper import AudioHelper
from deepaudio.protocol.model.codec import Codec
from deepaudio.evaluator.codec import CodecEvaluator
from deepaudio.plotter import plot_hist

from ..abc import WrapperABC
from ..utils.ola import overlap_add


class CodecWrapper(WrapperABC):
    model: Codec
    def __init__(
        self,
        model: Codec,
    ):
        """
        Args:
            model (Codec): The codec model to be wrapped.
            mono (bool, optional): If the input audio is mono or not. Defaults to False.
            sample_rate (int, optional): The sample rate of the input audio. Defaults to 44100.
        """
        super().__init__()

        self.model = model
        self.freeze()
        self.evaluator = CodecEvaluator(verbose=False)

    def encode(self, x):
        return self.model.encode(x)

    def decode(self, z):
        return self.model.decode(z)

    def forward(self, waveform: Tensor) -> Tensor:
        """
        Resconstruct the input waveform by `self.decode(self.encode(x))`

        Args:
            waveform (Tensor): (batch_size, num_channels, num_frames)

        Returns:
            Tensor: reconstructed waveform
        """
        z = self.encode(waveform).quantized_latents
        y = self.decode(z)
        return y

    @torch.inference_mode()
    def reconstruct(
        self,
        waveform: Tensor,
        window_size: int = -1,
        step: int = None,
        use_vmap: bool = False,
        verbose: bool = False,
        **vmap_kwds,
    ):
        return overlap_add(
            waveform,
            window_size,
            step=step,
            use_vmap=use_vmap,
            verbose=verbose,
            func=self.forward,
            **vmap_kwds
        )

    def _reconstruct_with_mask(
        self,
        x: Tensor,
        mask_ratio: float = 0.5,
    ):
        encode_output = self.encode(x)
        indices = encode_output.indices # (b n k)

        mask = _create_mask(indices.shape, mask_ratio, device=x.device)
        num_masked_tokens = indices.numel() - mask.sum()

        indices[~mask] = torch.randint(
            0, self.model.codebook_size,
            (num_masked_tokens,), device=self.device
        )

        codes = self.model.indices_to_codes(indices)
        z = self.model.project_codes(codes)
        return self.decode(z)

    def reconstruct_with_mask(
        self,
        waveform: Tensor,
        mask_ratio: float = 0.5,
        window_size: int = -1,
        step: int = None,
        use_vmap: bool = False,
        verbose: bool = False,
        **vmap_kwds,
    ):
        return overlap_add(
            waveform,
            window_size,
            step=step,
            use_vmap=use_vmap,
            verbose=verbose,
            func=lambda x: self._reconstruct_with_mask(x, mask_ratio),
            **vmap_kwds
        )

    @torch.inference_mode()
    def mix_waveforms(
        self,
        waveforms: Dict[str, Tensor],
        *,
        helper: AudioHelper = None,
        plot_codes: bool = True,
        plot_audios: bool = True,
    ):
        if helper is None:
            helper = AudioHelper().to(self.device)

        total_codes = 0
        recons = {}
        named_codes = {}
        for source, waveform in waveforms.items():
            waveform = self.preprocess_waveform(waveform).to(self.device)
            encode_output = self.encode(waveform)
            codes = encode_output.codebook_vectors
            z = self.model.project_codes(codes)
            named_codes[source] = codes
            recons[source] = self.model.decode(z)
            total_codes += codes

        named_codes["mixture"] = sum(named_codes.values()) / len(waveforms)
        z_mix = self.model.project_codes(named_codes["mixture"])
        recons["mixture"] = self.model.decode(z_mix)
        waveforms["mixture"] = sum(waveforms.values()) / len(waveforms)

        if plot_codes:
            helper.plot_codes(
                list(named_codes.values()),
                list(named_codes.keys()),
            )

        if plot_audios:
            helper.plot_audios(
                list(recons.values()),
                list(recons.keys()),
            )
        return recons


    # Plot
    def plot_codes(
        self,
        waveform_or_list: Tensor | list[Tensor],
        num_shows: int = 2,
    ):
        if isinstance(waveform_or_list, Tensor):
            waveform_or_list = [waveform_or_list]

        fig, axes = plt.subplots(len(waveform_or_list), num_shows)
        fig.subplots_adjust(wspace=0.5, hspace=0.3)

        for i, waveform in enumerate(waveform_or_list):
            waveform = self.preprocess_waveform(waveform)
            output = self.encode(waveform)
            indices = output.indices # (b t k)

            for j in range(num_shows):
                ax = axes[i, j] if axes.ndim == 2 else axes[j]
                plot_hist(indices[..., j], ax=ax)
                ax.set_ylabel(None)
                # ax.set_yticks([])

        return fig


def _create_mask(mask_shape, mask_ratio, device: str = "cpu"):
    mask = torch.ones(mask_shape, dtype=torch.bool, device=device).flatten(1)
    B, seq_len = mask.shape
    for i in range(B):
        num_masked_ids = max(1, int(seq_len * mask_ratio))
        selected_indices = torch.randperm(seq_len, device=device)[:num_masked_ids]
        mask[i, selected_indices] = 0
    return mask.view(*mask_shape)
# EOF