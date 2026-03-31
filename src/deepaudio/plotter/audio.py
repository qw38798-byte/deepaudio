import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from typing import List, Literal

import torch
import torchaudio.transforms as T
from torch import Tensor

from .basic import plot_hist


STFT_PARAMS = dict(
    n_fft=2048,
    hop_length=1024,
    win_length=2048,
    window_fn=torch.hann_window
)


@torch.no_grad()
def plot_audio(
    data: Tensor,
    title: str = None,
    use_mel: bool = True,
    stft: T.Spectrogram = T.Spectrogram(**STFT_PARAMS),
    mel: T.MelSpectrogram = T.MelSpectrogram(**STFT_PARAMS),
    axis_off: bool = True,
    ax: Axes = None,
    eps: float = 1e-10,
    device: str = "cpu"
):
    """
    Plot the spectrogram of raw waveform.

    Parameters
    ----------
    raw_waveform : Tensor
        Input waveform tensor. Shape should be (n_channels, n_samples).
    ax : Axes, optional
        The axes to plot on. If None, plt.gca() will be used.
    title : str, optional
        The title of the plot. If None, no title will be set.
    axis_off : bool, optional
        Whether to turn off the axis. Default is True.
    use_mel : bool, optional
        Whether to use mel transform. Default is True.
    eps : float, optional
        The epsilon value for numerical stability. Default is 1e-10.

    Returns
    -------
    ax : Axes
        The axes that was plotted on.
    """
    assert data.ndim == 2
    data = data.detach().mean(0, keepdim=True).to(device) # (1, t)

    if ax is None:
        ax = plt.gca()

    if use_mel:
        spectrogram = mel.to(device).forward(data) # 1 f t
    else:
        spectrogram = stft.to(device).forward(data).abs() # 1 f t

    ax = plot_spectrogram(spectrogram, ax=ax, eps=eps)
    if axis_off:
        ax.set_axis_off()
    if title is not None:
        ax.set_title(title)
    return ax


def plot_spectrogram(
    spectrogram: Tensor,
    *,
    ax: Axes = None,
    eps: float = 1e-10,
    **imshow_kwargs
):
    if ax is None:
        ax = plt.gca()

    assert 2 <= spectrogram.ndim <= 3

    if spectrogram.ndim == 3:
        spectrogram = spectrogram.mean(dim=0)

    spectrogram = 20 * torch.log10(spectrogram / (spectrogram.max() + eps) + eps)
    ax.imshow(spectrogram, **imshow_kwargs)
    return ax


def plot_audios(
    audio_list: List[Tensor],
    title_list: List[str] = None,
    *,
    max_samples: int = -1,
    orientation: Literal["row", "col"] = None,
    **plot_kwds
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
                   match the number of audio tensors in audio_list.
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

    Example:
        >>> audios = [torch.randn(2, 1, 16000), torch.randn(2, 1, 16000)]
        >>> figs = plot_audios(audios, ["Original", "Enhanced"], max_samples=2)
        >>> len(figs)  # Returns 2 figures for the 2 samples
        2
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
                    plot_kwds["title"] = title_list[audio_idx]
                else:
                    plot_kwds["title"] = title_list[sample_idx][audio_idx]

            # Handle single subplot case (no array of axes)
            ax = axes if len(audio_list) == 1 else axes[audio_idx]
            plot_audio(data=audio_list[audio_idx][sample_idx], ax=ax, **plot_kwds)

        fig_list.append(fig)

    return fig_list


@torch.no_grad()
def plot_code(
    data: Tensor,
    title: str = None,
    axis_off: bool = True,
    ax: Axes = None,
    eps: float = 1e-10,
    device: str = "cpu"
):
    ...