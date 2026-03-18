"""
Audio visualization and analysis utilities.
"""
import warnings
from typing import List, Literal, Optional, Tuple

import torch
import seaborn as sns
import matplotlib.pyplot as plt
from torch import nn, Tensor
from torchaudio.transforms import MelSpectrogram, Spectrogram, InverseSpectrogram
from torchaudio.functional import resample
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from deepaudio.example import color_your_night


class AudioHelper(nn.Module):
    """
    A utility class for audio visualization and spectrogram analysis.

    This class provides methods to compute and plot spectrograms (mel or linear)
    from audio tensors. It inherits from `nn.Module` primarily to leverage
    automatic device placement for its internal transforms (e.g., MelSpectrogram),
    allowing seamless operation on both CPU and GPU.

    **Key Features:**
    - Compute mel-spectrograms or linear spectrograms.
    - Generate publication-quality spectrogram plots for single or multiple audio clips.
    - Automatic handling of mono/stereo conversion and resampling.
    - Batch-aware plotting utilities for efficient visualization.

    **Attributes:**
        num_channels (int): Number of audio channels (1 for mono, 2 for stereo).
        sample_rate (int): Audio sample rate in Hz.
        duration (float): Duration of audio segments in seconds.
        example_input_array (Tensor): A pre-generated example audio tensor
            used for validation and demonstration, with shape
            `(1, num_channels, samples)`.

    Example:
        >>> helper = AudioHelper(sample_rate=22050, n_fft=1024, use_mel=True)
        >>> dummy_audio = torch.randn(1, 2, 22050 * 5)  # 5-second stereo
        >>> fig_list = helper.plot_audios([dummy_audio], ["Sample"])
        >>> # To compute a spectrogram:
        >>> spec = helper.mel_spectrogram(dummy_audio) if helper.use_mel else helper.spectrogram(dummy_audio)
    """
    num_channels: int
    duration: float
    sample_rate: int
    example_input_array: Tensor

    def __init__(
        self,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 10.,
        n_fft: int = 2048,
        n_mels: int = 128,
        example_input_array: Optional[Tensor] = None,
        use_mel: bool = True,
        **spec_kwargs
    ):
        """
        Initialize the AudioHelper with audio processing parameters.

        Args:
            num_channels: Number of audio channels. Defaults to 2 (stereo).
            sample_rate: Target sample rate in Hz. Defaults to 44100.
            duration: Default audio duration in seconds. Used to validate
                input shapes and generate example arrays.
            n_fft: Size of FFT window for spectrogram computation. Defaults to 2048.
            n_mels: Number of mel-frequency bins. Ignored if `use_mel=False`.
                Defaults to 128.
            example_input_array: A tensor of shape `(B, C, T)` to use as an example.
                If `None` (default), a synthetic stereo audio snippet is generated
                using `AudioExample.color_your_night`.
            use_mel: If `True` (default), initializes a MelSpectrogram transform;
                otherwise, initializes a linear Spectrogram transform.
            **spec_kwargs: Additional keyword arguments passed to the underlying
                `MelSpectrogram` or `Spectrogram` constructor (e.g., `hop_length`,
                `win_length`, `window_fn`).

        Raises:
            AssertionError: If generated or provided `example_input_array` does not
                match the expected shape `(B, num_channels, int(duration * sample_rate))`.
        """
        super().__init__()

        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration

        if use_mel:
            self.mel_spectrogram = MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                n_mels=n_mels,
                power=2,
                **spec_kwargs
            )
        else:
            self.spectrogram = Spectrogram(n_fft=n_fft, power=None, **spec_kwargs)
            self.inverse_spectrogram = InverseSpectrogram(n_fft=n_fft, **spec_kwargs)
        self.use_mel = use_mel

        if example_input_array is None:
            example_input_array, sr = color_your_night(
                num_frames=int(duration * 44100),
            )
            assert sr == 44100
            if sample_rate != sr:
                example_input_array = resample(example_input_array, sample_rate, sr)
            assert example_input_array.ndim == 2 and example_input_array.size(0) == 2

            if num_channels == 1:
                example_input_array = example_input_array.mean(dim=0, keepdim=True)

            example_input_array = example_input_array[None, ...]
        else:
            B, C, T = example_input_array.shape
            assert C == num_channels
            assert T == int(duration * sample_rate)

        self.example_input_array = example_input_array

    @staticmethod
    def plot_spectrogram(
        spectrogram: Tensor,
        *,
        ax: Axes = None,
        **imshow_kwargs
    ):
        """
        Static method to plot a spectrogram tensor on a matplotlib axes.

        This is a low-level plotting utility. For end-to-end audio visualization,
        consider using `plot_audio` or `plot_audios` instead.

        Args:
            spectrogram: Input spectrogram tensor of shape `(F, T)` or `(C, F, T)`.
                If 3-dimensional, the channel dimension is averaged.
            ax: Matplotlib axes to plot on. If `None`, uses the current axes
                (`plt.gca()`).
            **imshow_kwargs: Additional keyword arguments passed to `ax.imshow()`
                (e.g., `cmap`, `aspect`, `origin`).

        Returns:
            The matplotlib axes object with the plotted spectrogram.

        Example:
            >>> spec = torch.randn(128, 100)  # 128 frequency bins, 100 time frames
            >>> ax = AudioHelper.plot_spectrogram(spec, cmap='viridis')
        """
        if ax is None:
            ax = plt.gca()

        assert 2 <= spectrogram.ndim <= 3

        if spectrogram.ndim == 3:
            spectrogram = spectrogram.mean(dim=0)

        if "aspect" not in imshow_kwargs:
            imshow_kwargs["aspect"] = "auto"
        ax.imshow(spectrogram.detach().cpu(), **imshow_kwargs)
        return ax

    @torch.no_grad()
    def plot_audio(
        self,
        data: Tensor,
        title: str = None,
        axis_off: bool = True,
        ax: Axes = None,
        eps: float = 1e-10,
        **imshow_kwargs
    ):
        """
        Compute and plot the spectrogram of a single audio tensor.

        The audio is converted to mono by averaging channels, then transformed to
        a decibel-scaled spectrogram (mel or linear based on `self.use_mel`).

        Args:
            data: Input audio tensor of shape `(C, T)`.
            title: Optional title for the subplot.
            axis_off: If `True` (default), removes axis ticks and labels.
            ax: Matplotlib axes to plot on. If `None`, uses the current axes.
            eps: Small epsilon value to avoid log10 of zero.
            **imshow_kwargs: Additional arguments passed to the underlying
                `plot_spectrogram` method.

        Returns:
            The matplotlib axes object with the plotted audio spectrogram.

        Example:
            >>> helper = AudioHelper()
            >>> audio = torch.randn(2, 44100)  # 1-second stereo
            >>> ax = helper.plot_audio(audio, title="Random Noise", cmap='magma')
        """
        assert data.ndim == 2
        data = data.detach().mean(0, keepdim=True) # (1, t)

        if ax is None:
            ax = plt.gca()

        if self.use_mel:
            spectrogram = self.mel_spectrogram.forward(data) # 1 f t
        else:
            spectrogram = self.spectrogram.forward(data).abs() # 1 f t

        spectrogram = 20 * torch.log10(spectrogram / (spectrogram.max() + eps) + eps)
        ax = self.plot_spectrogram(spectrogram, ax=ax, **imshow_kwargs)

        if axis_off:
            ax.set_axis_off()
        if title is not None:
            ax.set_title(title)
        return ax

    def plot_audios(
        self,
        audio_list: List[Tensor],
        title_list: List[str] = None,
        *,
        max_samples: int = -1,
        orientation: Literal["row", "col"] = None,
        **plot_audio_kwargs
    ) -> List[plt.Figure]:
        """
        Plot waveform visualizations for multiple audio tensors with batch processing support.

        This function generates separate figures for each sample in the batch, arranging
        multiple audios in either row or column layout based on audio length.

        Args:
            audio_list: List of audio tensors to plot. Each tensor should have shape
                    [batch, channels, samples] for batched data or [channels, samples]
                    for single samples. Non-batched inputs are automatically expanded.
            title_list: Optional list of titles for each audio subplot. Length should
                    match the number of audio tensors in audio_list. Can be a flat list
                    (same titles for all samples) or a nested list
                    `List[List[str]]` for per-sample titles.
            max_samples: Maximum number of samples to plot from the batch. Use -1 to
                        plot all available samples. Positive values limit the number
                        of generated figures.
            orientation: Layout orientation for subplots. "row" arranges audios vertically,
                        "col" arranges horizontally. If None, automatically determines
                        based on audio length (row for long audios >4 seconds, col for short).
            **plot_kwds: Additional keyword arguments passed to the underlying plot_audio function.

        Returns:
            List of matplotlib Figure objects, one for each sample plotted. Each figure
            contains subplots for all audio tensors in the requested orientation.

        Raises:
            AssertionError: If `title_list` is provided but its length does not match
                the structure of `audio_list`.

        Example:
            >>> helper = AudioHelper()
            >>> # Batched example with shared titles
            >>> audios = [torch.randn(3, 2, 44100), torch.randn(3, 2, 44100)]
            >>> figs = helper.plot_audios(audios, ["Original", "Enhanced"], max_samples=2)
            >>> len(figs)  # Returns 2 figures for the first 2 samples
            2
            >>> # Unbatched example
            >>> mono_audio = torch.randn(1, 44100)
            >>> stereo_audio = torch.randn(2, 44100)
            >>> figs = helper.plot_audios([mono_audio, stereo_audio])
        """
        # Determine orientation automatically based on audio length
        # Use row layout for long audios (>4 seconds at 44.1kHz), column for short
        if orientation is None:
            orientation = "row" if audio_list[0].size(-1) > 4 * 44100 else "col"

        # Check if input is batched (has batch dimension)
        is_batched = audio_list[0].ndim > 2
        if not is_batched:
            # Add batch dimension for consistent processing
            audio_list = [x.unsqueeze(0) for x in audio_list]

        # Determine actual number of samples to plot
        num_samples = audio_list[0].size(0)
        if max_samples > 0:
            num_samples = min(num_samples, max_samples)

        fig_list = []

        if title_list is not None:
            shared_title = not isinstance(title_list[0], list)

        # Generate one figure per sample in the batch
        for sample_idx in range(num_samples):
            # Create subplots based on orientation
            if orientation == "row":
                fig, axes = plt.subplots(len(audio_list), 1)
            else:
                fig, axes = plt.subplots(1, len(audio_list))

            # Plot each audio tensor in the list
            for audio_idx in range(len(audio_list)):
                if title_list is not None:
                    if shared_title:
                        plot_audio_kwargs["title"] = title_list[audio_idx]
                    else:
                        plot_audio_kwargs["title"] = title_list[sample_idx][audio_idx]

                # Handle single subplot case (no array of axes)
                ax = axes if len(audio_list) == 1 else axes[audio_idx]
                self.plot_audio(data=audio_list[audio_idx][sample_idx], ax=ax, **plot_audio_kwargs)

            fig.tight_layout()
            fig_list.append(fig)

        return fig_list

    def plot_code(
        self,
        code: Tensor, # (time_steps, hidden_size)
        mix: float = -1.,
        max: float = 1.,
        *,
        title: str = None,
        show_colorbar: bool = True,
        axis_off: bool = True,
        ax: Axes = None,
        **plot_kwds
    ):
        if code.ndim > 2:
            warnings.warn(
                f"Code has more than 2 dimensions, got: {code.shape}"
            )
            code = code.flatten(start_dim=-2)

        code_min = code.min().item()
        code_max = code.max().item()
        if code_min < mix or code_max > max:
            warnings.warn(
                f"`code` values out of plotting range [{mix}, {max}]: "
                f"actual min={code_min:.6f}, max={code_max:.6f}.",
                RuntimeWarning,
                stacklevel=2,
            )

        if "cmap" not in plot_kwds:
            plot_kwds["cmap"] = "RdBu_r"

        if ax is None:
            ax = plt.gca()

        # Display as (hidden_size, time_steps): y-axis is feature/channel index.
        sns.heatmap(
            data=code.detach().transpose(0, 1).cpu(),
            vmin=mix,
            vmax=max,
            ax=ax,
            cbar=show_colorbar,
            xticklabels=False,
            yticklabels=False,
            **plot_kwds
        )

        if title is not None:
            ax.set_title(title)
        if axis_off:
            ax.set_axis_off()
        return ax

    def plot_codes(
        self,
        code_list: List[Tensor],
        title_list: List[str] = None,
        *,
        max_samples: int = -1,
        orientation: Literal["row", "col"] | None = None,
        **plot_code_kwargs
    ) -> List[plt.Figure]:
        """
        Plot multiple code tensors with optional batch handling.

        Args:
            code_list: List of code tensors. Each tensor should be `(B, T, C)` for batched
                input or `(T, C)` for a single sample.
            title_list: Optional titles for each subplot. Supports either a flat list
                shared across samples or nested list with per-sample titles.
            max_samples: Maximum number of samples to visualize. `-1` means all.
            orientation: Subplot layout. `"row"` stacks vertically, `"col"` horizontally.
                If None, defaults to `"row"` when sequence length is large, else `"col"`.
            **plot_code_kwargs: Additional kwargs forwarded to `plot_code`.

        Returns:
            List of figures, one per sample.
        """
        code_list = [x.flatten(start_dim=-2) for x in code_list]

        if orientation is None:
            orientation = "row" if code_list[0].size(-2) > 64 else "col"

        is_batched = code_list[0].ndim > 2
        if not is_batched:
            code_list = [x.unsqueeze(0) for x in code_list]

        num_samples = code_list[0].size(0)
        if max_samples > 0:
            num_samples = min(num_samples, max_samples)

        fig_list: List[plt.Figure] = []

        if title_list is not None:
            shared_title = not isinstance(title_list[0], list)

        for sample_idx in range(num_samples):
            if orientation == "row":
                fig, axes = plt.subplots(len(code_list), 1)
            else:
                fig, axes = plt.subplots(1, len(code_list))

            for code_idx in range(len(code_list)):
                if title_list is not None:
                    if shared_title:
                        plot_code_kwargs["title"] = title_list[code_idx]
                    else:
                        plot_code_kwargs["title"] = title_list[sample_idx][code_idx]

                ax = axes if len(code_list) == 1 else axes[code_idx]
                self.plot_code(code=code_list[code_idx][sample_idx], ax=ax, **plot_code_kwargs)

            fig.tight_layout()
            fig_list.append(fig)

        return fig_list
# EOF
