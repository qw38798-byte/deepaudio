try:
    import torchcodec
    _USE_TORCHCODEC = True
except Exception:
    torchcodec = None
    _USE_TORCHCODEC = False

try:
    import soundfile as sf
    _USE_SOUNDFILE = True
except ImportError:
    sf = None
    _USE_SOUNDFILE = False

import torchaudio

from typing import Optional
import warnings

from pathlib import Path
from torch import Tensor


def save(
    uri: Path | str,
    data: Tensor,
    sample_rate: int,
    *,
    channels_first: bool = True,
    backend: Optional[str] = None,
    **kwargs,
):
    """
    Save audio waveform.

    Args:
        uri: Output file path.
        data: Audio tensor, shape `(channels, time)` by default. If `channels_first=False`,
            expects `(time, channels)`.
        sample_rate: Sample rate in Hz.
        channels_first: Input tensor layout flag.
        backend: Optional torchaudio backend (used in fallback path).
        **kwargs: Forwarded to backend saver.
    """
    file_path = Path(uri)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    waveform = data.detach().cpu()
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim != 2:
        raise ValueError(f"Expected 1D/2D waveform, got shape={tuple(waveform.shape)}")

    if not channels_first:
        waveform = waveform.transpose(0, 1)

    if _USE_TORCHCODEC:
        codec_kwargs = dict(kwargs)
        codec_kwargs.pop("channels_first", None)
        codec_kwargs.pop("backend", None)
        try:
            torchcodec.encoders.AudioEncoder(
                waveform, sample_rate=int(sample_rate)
            ).to_file(str(file_path), **codec_kwargs)
            return
        except Exception as e:
            warnings.warn(f"torchcodec save failed, fallback to torchaudio: {e}")

    ta_kwargs = dict(kwargs)
    ta_kwargs.pop("channels_first", None)
    ta_kwargs.pop("backend", None)

    try:
        torchaudio.save(
            str(file_path),
            waveform,
            int(sample_rate),
            channels_first=True,
            backend=backend,
            **ta_kwargs,
        )
    except Exception as e:
        if not _USE_SOUNDFILE:
            raise
        warnings.warn(f"torchaudio save failed, fallback to soundfile: {e}")
        sf.write(
            str(file_path),
            waveform.transpose(0, 1).numpy(),
            int(sample_rate),
        )


def load(
    uri: Path | str,
    *,
    frame_offset: int = 0,
    num_frames: int = -1,
    backend: Optional[str] = None,
    normalize: bool = True,
    channels_first: bool = True,
    channel_mode: str = "average",
):
    """
    Load audio as `(channels, time)` by default.

    Args:
        uri: Audio file path.
        sample_rate: Optional target sample rate. Resamples when needed.
        num_channels: Optional target channels.
        frame_offset: Start frame offset.
        num_frames: Number of frames to load. `-1` means all.
        backend: Optional torchaudio backend when torchaudio path is used.
        normalize: Forwarded to torchaudio path.
        channels_first: Return format for torchaudio path.
        channel_mode: Channel conversion strategy when `num_channels` mismatches.
            - `"average"`: average channels, then repeat if needed.
            - `"first"`: keep first channel(s), repeat when short.

    Returns:
        waveform: `Tensor` shaped `(channels, time)` if `channels_first=True`, else `(time, channels)`.
        sample_rate: Effective sample rate after optional resample.
    """
    if frame_offset < 0:
        raise ValueError("`frame_offset` must be non-negative.")
    if num_frames == 0:
        raise ValueError("`num_frames` must be -1 or a positive integer.")

    waveform: Tensor
    sample_rate: int

    if _USE_TORCHCODEC:
        try:
            decoder = torchcodec.decoders.AudioDecoder(str(uri))
            meta = decoder.metadata
            sample_rate = int(meta.sample_rate)
            source_num_channels = int(getattr(meta, "num_channels", 0) or 0)

            if num_frames < 0:
                samples = decoder.get_all_samples().data
            else:
                start = frame_offset / sample_rate
                end = (frame_offset + num_frames) / sample_rate
                samples = decoder.get_samples_played_in_range(start, end).data

            waveform = _ensure_channels_first(samples, source_num_channels)
        except Exception as e:
            warnings.warn(f"torchcodec load failed, fallback to torchaudio: {e}")
            waveform, sample_rate = _load_with_torchaudio(
                uri,
                frame_offset=frame_offset,
                num_frames=num_frames,
                normalize=normalize,
                backend=backend,
            )
    else:
        waveform, sample_rate = _load_with_torchaudio(
            uri,
            frame_offset=frame_offset,
            num_frames=num_frames,
            normalize=normalize,
            backend=backend,
        )

    if not channels_first:
        waveform = waveform.transpose(0, 1)

    return waveform, sample_rate


def _ensure_channels_first(waveform: Tensor, num_channels_hint: int = 0):
    if waveform.ndim == 1:
        return waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError(f"Expected 1D/2D waveform, got shape={tuple(waveform.shape)}")

    if num_channels_hint > 0:
        if waveform.size(0) == num_channels_hint:
            return waveform
        if waveform.size(1) == num_channels_hint:
            return waveform.transpose(0, 1)

    # Heuristic fallback: small dimension is usually channels.
    if waveform.size(0) <= 8 and waveform.size(1) > waveform.size(0):
        return waveform
    if waveform.size(1) <= 8 and waveform.size(0) > waveform.size(1):
        return waveform.transpose(0, 1)
    return waveform


def _load_with_torchaudio(
    uri: Path | str,
    *,
    frame_offset: int,
    num_frames: int,
    normalize: bool,
    backend: Optional[str],
):
    try:
        return torchaudio.load(
            str(uri),
            frame_offset=frame_offset,
            num_frames=num_frames,
            normalize=normalize,
            channels_first=True,
            backend=backend,
        )
    except Exception as e:
        if not _USE_SOUNDFILE:
            raise
        warnings.warn(f"torchaudio load failed, fallback to soundfile: {e}")
        return _load_with_soundfile(uri, frame_offset=frame_offset, num_frames=num_frames)


def _load_with_soundfile(
    uri: Path | str,
    *,
    frame_offset: int,
    num_frames: int,
):
    frames = -1 if num_frames < 0 else num_frames
    waveform, sample_rate = sf.read(
        str(uri),
        start=frame_offset,
        frames=frames,
        dtype="float32",
        always_2d=True,
    )
    waveform = Tensor(waveform).transpose(0, 1)
    return waveform, int(sample_rate)
