"""
Audio codec reconstruction loss factories and presets.
"""
from enum import StrEnum, auto

from deepaudio.protocol.loss import SingleLossType

from ..multiple import MultipleLoss
from ..single import SDRLoss
from ..multiple.spectral import MultiScaleSTFTLoss, MultiScaleMelLoss


class PresetType(StrEnum):
    DAC = auto()
    DYNACODEC = auto()
    DYNASEP = auto()


class CodecLoss(MultipleLoss):
    """
    A factory class for creating standardized reconstruction loss combinations
    used in neural audio codec training.

    This class inherits from `MultipleLoss` and provides preset configurations
    (`from_preset`) that bundle specific time-domain and frequency-domain loss
    functions with empirically tuned weights. These presets correspond to
    established configurations from published codec implementations.

    **Available Presets:**

    - **`"DAC"`**: A simpler, frequency-focused loss from the Descript Audio Codec.
    - **`"DynaCodec"`**: A comprehensive loss combining time and frequency domains,
      with heavy emphasis on spectral accuracy.

    **Why use presets?**
    They ensure reproducibility and fair comparison when re-implementing or
    benchmarking against specific codec architectures. Instead of manually
    configuring loss weights (which are highly sensitive), you can directly use
    the same combination reported in the literature.
    """
    @classmethod
    def from_preset(
        cls,
        name: PresetType,
        **multiple_loss_kwargs
    ) -> 'CodecLoss':
        """
        Create a `RecLoss` instance from a named preset configuration.

        Args:
            name: The name of the preset configuration.
                - `"DAC"`: Loss configuration from the **Descript Audio Codec**.
                    Focuses solely on multi-scale mel-spectral loss.
                - `"DynaCodec"`: Loss configuration from **DynaCodec**. 
                    Balances time-domain (SI-SDR) and multi-scale frequency-domain (Mel + STFT) losses.
                - `"Balanced"`: *[Placeholder]* A potentially more balanced or
                    custom configuration. (Currently not implemented in the provided code).
            **multiple_loss_kwargs: Additional keyword arguments passed directly to
                the `MultipleLoss` constructor (the parent class). This allows
                overriding or supplementing the preset's default behavior.
                Common arguments include:
                - `loss_weights`: Override the preset's static weights.
                - `use_uncertainty` / `use_deviation`: Enable learned balancing.
                - `normalized`: Change normalization behavior.

        Returns:
            An instance of `RecLoss` (a subclass of `MultipleLoss`) configured
            according to the chosen preset.

        Raises:
            ValueError: If the provided `name` does not match any implemented preset.

        Example:
            >>> # Reproduce the exact DAC loss setup
            >>> loss_fn = RecLoss.from_preset("DAC")
            >>> total_loss, loss_dict = loss_fn(pred_audio, target_audio)
            >>>
            >>> # Use DynaCodec preset but enable uncertainty-based weighting
            >>> loss_fn = RecLoss.from_preset("DynaCodec", use_uncertainty=True)
            >>>
            >>> # Use DAC preset but override the default weights
            >>> loss_fn = RecLoss.from_preset("DAC", loss_weights=[5.0], normalized=False)

        Note:
            The preset configurations (especially weights) are **not arbitrary**.
            They are carefully chosen (or copied from source implementations) to
            balance the gradient scales of different loss components. Changing
            them significantly may require retuning the training process.
        """
        match name:
            case PresetType.DAC:
                # Origin: https://github.com/descriptinc/descript-audio-codec/blob/main/dac/nn/loss.py
                # DAC uses a single, comprehensive multi-scale mel-spectrogram loss.
                multi_mel = MultiScaleMelLoss(
                    sample_rate=44100,
                    n_fft_list=(2048, 1024, 512, 256, 128, 64, 32),  # 7 scales
                    n_mels_list=(320, 160, 80, 40, 20, 10, 5),         # Corresponding mel bins
                    single_loss_types=[SingleLossType.LOG_MAG]              # Log-magnitude distance
                )
                return cls(
                    loss_modules=[multi_mel],
                    loss_names=["multi_mel"],
                    **multiple_loss_kwargs
                )
            case PresetType.DYNACODEC:
                # DynaCodec combines time and frequency domain losses for a more
                # balanced objective. Note the high weight (10x) on spectral terms.
                multi_mel = MultiScaleMelLoss(
                    sample_rate=44100,
                    n_fft_list=(2048, 1024, 512, 256, 128, 64, 32),
                    n_mels_list=(320, 160, 80, 40, 20, 10, 5),
                    single_loss_types=[SingleLossType.LOG_MAG]
                )
                multi_stft = MultiScaleSTFTLoss(
                    n_fft_list=(2048, 1024, 512, 256),  # 4 STFT scales
                    single_loss_types=[SingleLossType.LOG_MAG]
                )
                si_sdr = SDRLoss()  # Scale-invariant Signal-to-Distortion Ratio
                return cls(
                    loss_modules=[si_sdr, multi_mel, multi_stft],
                    loss_names=["si_sdr", "multi_mel", "multi_stft"],
                    loss_weights=[1., 10., 10.],  # Spectral losses are weighted 10x higher
                    **multiple_loss_kwargs
                )
            # Note: The "Balanced" case is not implemented in the provided code snippet.
            # It would need to be defined here if required.
            # case "Balanced":
            #     ... # Custom configuration
            case PresetType.DYNASEP:
                multi_mel = MultiScaleMelLoss(
                    sample_rate=44100,
                    n_fft_list=(2048, 1024, 512, 256, 128, 64, 32),
                    n_mels_list=(320, 160, 80, 40, 20, 10, 5),
                    single_loss_types=[SingleLossType.LOG_MAG]
                )
                multi_stft = MultiScaleSTFTLoss(
                    n_fft_list=(2048, 1024, 512, 256),  # 4 STFT scales
                    single_loss_types=[SingleLossType.LOG_MAG]
                )
                si_sdr = SDRLoss()  # Scale-invariant Signal-to-Distortion Ratio
                return cls(
                    loss_modules=[si_sdr, multi_mel, multi_stft],
                    loss_names=["si_sdr", "multi_mel", "multi_stft"],
                    loss_weights=[1., 10., 10.],  # Spectral losses are weighted 10x higher
                    **multiple_loss_kwargs
                )
            case _:
                # This handles the situation where an unsupported preset name is provided.
                raise ValueError(
                    f"Unknown preset name: '{name}'. "
                    f"Supported presets are: {', '.join(['DAC', 'DynaCodec'])}"
                )
# EOF
