from typing import List, Optional, Tuple

from torch import Tensor
from torchaudio.transforms import Spectrogram, MelSpectrogram

from deepaudio.protocol.loss import MultipleLossType, SingleLossType

from .abc import MultipleLoss
from ..utils import SingleLossRegistry, MultipleLossRegistry


@MultipleLossRegistry.register(MultipleLossType.STFT)
class STFTLoss(MultipleLoss):
    def __init__(
        self,
        n_fft: int = 2048,
        single_loss_types: List[SingleLossType] = [SingleLossType.LOG_MAG],
        hop_length: Optional[int] = None,
        **multiple_loss_kwargs,
    ):
        """ STFT spectral loss.
        """
        super().__init__(
            loss_modules=[
                SingleLossRegistry.create(single_loss_type)
                for single_loss_type in single_loss_types
            ],
            loss_names=[str(single_loss_type) for single_loss_type in single_loss_types],
            **multiple_loss_kwargs,
        )
        self.stft = Spectrogram(
            n_fft=n_fft,
            hop_length=hop_length,
            power=None,
        )

    def forward(self, input: Tensor, target: Tensor):
        input = self.stft.forward(input)
        target = self.stft.forward(target)
        return super().forward(input, target)


@MultipleLossRegistry.register(MultipleLossType.MEL)
class MelLoss(MultipleLoss):
    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 2048,
        n_mels: int = 128,
        single_loss_types: List[SingleLossType] = [SingleLossType.LOG_MAG],
        **multiple_loss_kwargs
    ):
        """ Mel-spectrogram loss.
        """
        super().__init__(
            loss_modules=[
                SingleLossRegistry.create(single_loss_type)
                for single_loss_type in single_loss_types
            ],
            loss_names=[str(single_loss_type) for single_loss_type in single_loss_types],
            **multiple_loss_kwargs
        )

        self.mel = MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels
        )

    def forward(self, input: Tensor, target: Tensor):
        input = self.mel.forward(input)
        target = self.mel.forward(target)
        return super().forward(input, target)


@MultipleLossRegistry.register(MultipleLossType.MULTI_SCALE_MEL)
class MultiScaleMelLoss(MultipleLoss):
    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft_list: Tuple[int, ...] = (2048, 1024, 512, 256, 128, 64, 32),
        n_mels_list: Tuple[int, ...] = (320, 160, 80, 40, 20, 10, 5),
        single_loss_types: List[SingleLossType] = [SingleLossType.LOG_MAG],
        *,
        mel_loss_kwargs: Optional[dict] = None,
        **multiple_loss_kwargs
    ):
        """ Multi-scale Mel-spectrogram loss.

        Combines multiple Mel losses at different resolutions.
        Uses Balancer for automatic weight tuning.
        """

        if mel_loss_kwargs is None:
            mel_loss_kwargs = {}

        super().__init__(
            loss_modules = [
                MelLoss(
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    n_mels=n_mels,
                    single_loss_types=single_loss_types,
                    **mel_loss_kwargs
                )
                for n_fft, n_mels in zip(n_fft_list, n_mels_list)
            ],
            loss_names=[
                f"n_fft={n_fft}, n_mels={n_mels}"
                for n_fft, n_mels in zip(n_fft_list, n_mels_list)
            ],
            **multiple_loss_kwargs
        )


@MultipleLossRegistry.register(MultipleLossType.MULTI_SCALE_STFT)
class MultiScaleSTFTLoss(MultipleLoss):
    def __init__(
        self,
        n_fft_list: Tuple[int, ...] = (2048, 1024, 512, 256),
        single_loss_types: List[SingleLossType] = [SingleLossType.LOG_MAG],
        *,
        stft_loss_kwargs: Optional[dict] = None,
        **multiple_loss_kwargs
    ):
        """Multi-scale STFT loss.

        From: DDSP (Differentiable Digital Signal Processing)
        Paper: https://arxiv.org/abs/2001.04643

        Combines multiple STFT losses at different scales.
        Uses Balancer for automatic weight tuning.
        """
        if stft_loss_kwargs is None:
            stft_loss_kwargs = {}

        super().__init__(
            loss_modules = [
                STFTLoss(
                    n_fft=n_fft,
                    single_loss_types=single_loss_types,
                    **stft_loss_kwargs
                )
                for n_fft in n_fft_list
            ],
            loss_names=[
                f"n_fft={n_fft}" for n_fft in n_fft_list
            ],
            **multiple_loss_kwargs
        )
# EOF
