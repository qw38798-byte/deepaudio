from typing import Callable, Tuple, Optional, List

from torch import Tensor
from torchaudio.transforms import Spectrogram, MelSpectrogram

from .registry import CriterionRegistry, LossRegistry
from .types import CriterionType, LossType

from .multiple import MultipleLoss

LOSS_FN = Callable[[Tensor, Tensor], Tensor]


@LossRegistry.register(LossType.STFT)
class STFTLoss(MultipleLoss):
    def __init__(
        self,
        n_fft: int = 2048,
        criterion_list: List[CriterionType] = [CriterionType.LOG_MAG],
        **multiple_loss_kwargs,
    ):
        """ STFT spectral loss.
        """
        super().__init__(
            module_list=[
                CriterionRegistry.create(criterion) for criterion in criterion_list
            ],
            name_list=criterion_list,
            **multiple_loss_kwargs,
        )
        self.stft = Spectrogram(n_fft=n_fft, power=None)

    def forward(self, input: Tensor, target: Tensor):
        input = self.stft.forward(input)
        target = self.stft.forward(target)
        return super().forward(input, target)


@LossRegistry.register(LossType.MEL)
class MelLoss(MultipleLoss):
    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 2048,
        n_mels: int = 128,
        criterion_list: List[CriterionType] = [CriterionType.LOG_MAG],
        **multiple_loss_kwargs
    ):
        """ Mel-spectrogram loss.
        """
        super().__init__(
            module_list=[
                CriterionRegistry.create(criterion) for criterion in criterion_list
            ],
            name_list=criterion_list,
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


@LossRegistry.register(LossType.MULTI_MEL)
class MultiMelLoss(MultipleLoss):
    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft_list: Tuple[int, ...] = (2048, 1024, 512, 256, 128, 64, 32),
        n_mels_list: Tuple[int, ...] = (320, 160, 80, 40, 20, 10, 5),
        criterion_list: CriterionType = [CriterionType.LOG_MAG],
        *,
        mel_kwargs: Optional[dict] = {},
        **multiple_loss_kwargs
    ):
        """ Multi-scale Mel-spectrogram loss.

        Combines multiple Mel losses at different resolutions.
        Uses Balancer for automatic weight tuning.
        """

        super().__init__(
            module_list = [
                MelLoss(
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    n_mels=n_mels,
                    criterion_list=criterion_list,
                    **mel_kwargs
                )
                for n_fft, n_mels in zip(n_fft_list, n_mels_list)
            ],
            name_list=[
                f"n_fft={n_fft}, n_mels={n_mels}"
                for n_fft, n_mels in zip(n_fft_list, n_mels_list)
            ],
            **multiple_loss_kwargs
        )


class MultiSTFTLoss(MultipleLoss):
    def __init__(
        self,
        n_fft_list: Tuple[int, ...] = (2048, 1024, 512, 256),
        criterion_list: CriterionType = [CriterionType.LOG_MAG],
        *,
        stft_kwargs: Optional[dict] = {},
        **multiple_loss_kwargs
    ):
        """Multi-scale STFT loss.

        From: DDSP (Differentiable Digital Signal Processing)
        Paper: https://arxiv.org/abs/2001.04643

        Combines multiple STFT losses at different scales.
        Uses Balancer for automatic weight tuning.
        """
        super().__init__(
            module_list = [
                STFTLoss(
                    n_fft=n_fft,
                    criterion_list=criterion_list,
                    **stft_kwargs
                )
                for n_fft in n_fft_list
            ],
            name_list=[
                f"n_fft={n_fft}" for n_fft in n_fft_list
            ],
            **multiple_loss_kwargs
        )
# EOF