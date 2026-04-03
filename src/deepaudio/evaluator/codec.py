import warnings
from typing import Tuple
from pathlib import Path

import pandas as pd
from torch import nn, Tensor

from deepaudio.loss.single import SDRLoss
from deepaudio.loss.multiple import MultiScaleMelLoss, MultiScaleSTFTLoss
from deepaudio.protocol.loss import SingleLossType


class CodecEvaluator(nn.Module):
    _path_to_df: str = "codec.csv"

    """
    A comprehensive audio evaluation module that computes multiple audio quality metrics.

    This module calculates Mel-spectrogram distance, STFT distance, and SI-SNR (Scale-Invariant
    Signal-to-Distortion Ratio) between input and target audio signals. It follows the DAC evaluation
    methodology with multiple resolution analysis.
    """
    def __init__(self, verbose: bool=True):
        super().__init__()

        # Mel-spectrogram distance configuration following DAC approach
        # Multiple resolutions for comprehensive spectral analysis
        n_fft_list: Tuple[int] = (2048, 1024, 512, 256, 128, 64, 32)
        n_mels_list: Tuple[int] = (320, 160, 80, 40, 20, 10, 5)

        # Multi-resolution Mel-spectrogram loss
        self.mel_loss = MultiScaleMelLoss(
            sample_rate=44100,
            n_fft_list=n_fft_list,
            n_mels_list=n_mels_list,
            single_loss_types=[SingleLossType.LOG_MAG],
            normalized=False,
        )

        # STFT distance configuration following DAC approach
        # Using two different FFT sizes for multi-resolution analysis
        self.stft_loss = MultiScaleSTFTLoss(
            n_fft_list=(2048, 512),
            single_loss_types=[SingleLossType.LOG_MAG],
            normalized=False,
        )

        self.sdr = SDRLoss(scale_invariant=False)

        self.si_sdr = SDRLoss(scale_invariant=True)

        self.verbose = verbose

    def mel_distance(self, input: Tensor, target: Tensor) -> Tensor:
        """
        Compute multi-resolution Mel-spectrogram distance between input and target.

        Args:
            input: Estimated audio signal tensor
            target: Reference audio signal tensor

        Returns:
            Combined Mel-spectrogram loss across multiple resolutions
        """
        loss, loss_dict = self.mel_loss(input, target)
        if self.verbose:
            return loss, loss_dict
        else:
            return loss

    def stft_distance(self, input: Tensor, target: Tensor) -> Tensor:
        """
        Compute multi-resolution STFT distance between input and target.

        Args:
            input: Estimated audio signal tensor
            target: Reference audio signal tensor

        Returns:
            Combined STFT loss across multiple resolutions
        """
        loss, loss_dict = self.stft_loss(input, target)
        if self.verbose:
            return loss, loss_dict
        else:
            return loss

    def forward(self, input: Tensor, target: Tensor) -> dict:
        """
        Comprehensive audio evaluation returning multiple quality metrics.

        Args:
            input: Estimated audio signal tensor
            target: Reference audio signal tensor

        Returns:
            Dictionary containing:
            - mel: Multi-resolution Mel-spectrogram distance
            - stft: Multi-resolution STFT distance
            - si_sdr: Scale-Invariant Signal-to-Distortion Ratio
            - sdr: Signal-to-Distortion Ratio
        """
        if input.size(-1) < target.size(-1):
            warnings.warn(
                "Input audio is shorter than target audio. "
                f"Input: {input.size(-1)}, Target: {target.size(-1)}"
            )
            target = target[..., :input.size(-1)]

        input = input - input.mean(dim=-1, keepdim=True)
        target = target - target.mean(dim=-1, keepdim=True)
        metric = dict(
            mel=self.mel_distance(input, target),
            stft=self.stft_distance(input, target),
            si_snr=-self.si_sdr(input, target).mean(), #
            sdr=-self.sdr(input, target).mean(),
        )
        return metric

    @property
    def dataframe(self):
        return pd.read_csv(self._path_to_df)

    def eval_and_save(
        self,
        input: Tensor,
        target: Tensor,
        save_path: Path = None,
        **kwargs
    ):
        metric = self.forward(input, target)
        metric = {k: v.item() for k, v in metric.items()}
        df = pd.DataFrame([kwargs | metric])
        if save_path is None:
            save_path = self._path_to_df
        save_path = Path(save_path)

        if not save_path.exists():
            df.to_csv(save_path, index=False, mode="w")
        else:
            df.to_csv(save_path, index=False, mode="a", header=False)
        return metric
# EOF
