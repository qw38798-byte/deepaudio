# origin: https://github.com/bytedance/music_source_separation/blob/master/bytesep/losses.py

from enum import StrEnum, auto

from deepaudio.protocol.loss import SingleLossType

from ..multiple import MultipleLoss, STFTLoss
from ..single import L1Loss


class Preset(StrEnum):
    L1_WAV = auto()
    L1_WAV_L1_SP = auto()
    L1_WAV_L1_COMPRESSED_SP = auto()


class MSSLoss(MultipleLoss):
    @classmethod
    def from_preset(
        cls,
        preset: Preset = Preset.L1_WAV_L1_COMPRESSED_SP,
        sample_rate: int = 44100,
        **multiple_loss_kwargs
    ):
        match preset:
            case Preset.L1_WAV:
                return cls(loss_modules=[L1Loss()], loss_names=["L1"], **multiple_loss_kwargs)
            case Preset.L1_WAV_L1_SP:
                return cls(
                    loss_modules=[
                        L1Loss(),
                        STFTLoss(
                            single_loss_types=[SingleLossType.L1],
                            hop_length=sample_rate // 100,
                        )
                    ],
                    loss_names=["L1_WAV", "L1_SP"],
                    **multiple_loss_kwargs
                )
            case Preset.L1_WAV_L1_COMPRESSED_SP:
                return cls(
                    loss_modules=[
                        L1Loss(),
                        STFTLoss(
                            single_loss_types=[SingleLossType.COMPRESSED_SP],
                            hop_length=sample_rate // 100,
                        )
                    ],
                    loss_names=["L1_WAV", "L1_COMPRESSED_SP"],
                    **multiple_loss_kwargs
                )
            case _:
                raise ValueError(f"Unknown preset: {preset}")