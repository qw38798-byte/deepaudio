from pathlib import Path
from typing import  Dict

import torch
from torch import Tensor
from lightning.pytorch import LightningModule

from deepaudio.utils.io import IOHandler
from deepaudio.utils.helper import AudioHelper
from deepaudio.datasets.types import DatasetName
from deepaudio.protocol.model.codec import Codec
from deepaudio.evaluator.codec import CodecEvaluator

from .plot import PlotMixin
from .. import utils


class CodecWrapper(PlotMixin, LightningModule):
    save_ext: str = "mp3"

    _eval_functions = {}
    @classmethod
    def register(cls, name):
        def decorator(func):
            cls._eval_functions[name] = func
            return func
        return decorator

    def __init__(
        self,
        model: Codec,
        mono: bool = False, # True If in_channels=1
        sample_rate: int = 44100,
    ):
        """
        Args:
            model (Codec): The codec model to be wrapped.
            mono (bool, optional): If the input audio is mono or not. Defaults to False.
            sample_rate (int, optional): The sample rate of the input audio. Defaults to 44100.
        """
        super().__init__()

        self.model = model

        if hasattr(model, "num_channels"):
            mono = model.num_channels == 1

        self.mono = mono
        self.sample_rate = sample_rate
        self.freeze()

        self.io_handler = IOHandler()
        self.evaluator = CodecEvaluator(verbose=False)

    def encode(self, x):
        return self.model.encode(x)

    def decode(self, z):
        return self.model.decode(z)

    def forward(self, waveform: Tensor) -> Tensor:
        """
        Resconstruct the input waveform by `self.decode(self.encode(x))`

        Args:
            waveform (Tensor): (num_channels, num_frames)

        Returns:
            Tensor: reconstructed waveform
        """
        assert waveform.ndim == 2
        dim = 1 if self.mono else 0
        x = waveform.unsqueeze(dim)
        z = self.encode(x).z
        y = self.decode(z)
        return y.squeeze(dim)

    def _reconstruct_with_mask(
        self,
        waveform: Tensor,
        mask_ratio: float = 0.5,
    ):
        assert waveform.ndim == 2
        dim = 1 if self.mono else 0
        x = waveform.unsqueeze(dim)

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
        return self.decode(z).squeeze(dim)

    def reconstruct_with_mask(
        self,
        waveform: Tensor,
        mask_ratio: float = 0.5,
        save_to_disk: bool = False,
        model_name: str = "model",
        sample_rate: int = 44100,
    ):
        recon = self._reconstruct_with_mask(waveform, mask_ratio)
        if save_to_disk:
            self.save_waveforms(
                {
                   f"mask_ratio={mask_ratio}": recon,
                },
                save_dir=f"reconstruct/{model_name}/",
                sample_rate=sample_rate
            )
        return recon

    def reconstruct(
        self,
        waveform: Tensor,
        window_size: int = -1,
        step: int = None,
        use_vmap: bool = False,
        verbose: bool = False,
        **vmap_kwds,
    ):
        return utils.ola.overlap_add(
            waveform,
            window_size,
            step=step,
            use_vmap=use_vmap,
            verbose=verbose,
            func=self.forward,
            **vmap_kwds
        )

    def save_waveforms(
        self,
        named_waveforms: Dict[str, Tensor],
        save_dir: Path,
        sample_rate: int,
    ):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for name, waveform in named_waveforms.items():
            self.io_handler.save_audio(
                save_dir / f"{name}.{self.save_ext}",
                waveform,
                sample_rate
            )

    def eval_on(self, dataset: DatasetName, *args, **kwargs):
        return self._eval_functions[dataset](self, *args, **kwargs)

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
            waveform = self._preprocess(waveform).to(self.device)
            encode_output = self.encode(waveform)
            codes = encode_output.codes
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

    def _preprocess(self, waveform: Tensor):
        assert waveform.ndim == 2
        if self.mono:
            waveform = waveform.mean(dim=0, keepdim=True)
        else:
            assert waveform.size(0) == 2
        return waveform[None]


def _create_mask(mask_shape, mask_ratio, device: str = "cpu"):
    mask = torch.ones(mask_shape, dtype=torch.bool, device=device).flatten(1)
    B, seq_len = mask.shape
    for i in range(B):
        num_masked_ids = max(1, int(seq_len * mask_ratio))
        selected_indices = torch.randperm(seq_len, device=device)[:num_masked_ids]
        mask[i, selected_indices] = 0
    return mask.view(*mask_shape)
# EOF