import random
from dataclasses import dataclass

import torch
from torchaudio.functional import resample


@dataclass
class AudioInfo:
    sample_rate: int
    num_channels: int
    duration: float


_USE_TORCHCODEC = False
_TORCHCODEC_DECODER = None

try:
    from torchcodec.decoders import AudioDecoder
    _USE_TORCHCODEC = True
    _TORCHCODEC_DECODER = AudioDecoder
except Exception:
    import torchaudio
    _USE_TORCHCODEC = False

try:
    import soundfile as sf
    _USE_SOUNDFILE = True
except ImportError:
    sf = None
    _USE_SOUNDFILE = False


def get_audio_info(path: str) -> AudioInfo:
    if _USE_TORCHCODEC:
        decoder = _TORCHCODEC_DECODER(path)
        meta = decoder.metadata
        return AudioInfo(
            sample_rate=meta.sample_rate,
            num_channels=meta.num_channels,
            duration=meta.duration_seconds_from_header,
        )
    else:
        try:
            info = torchaudio.info(path)
            return AudioInfo(
                sample_rate=info.sample_rate,
                num_channels=info.num_channels,
                duration=info.num_frames / info.sample_rate,
            )
        except Exception:
            if not _USE_SOUNDFILE:
                raise
            info = sf.info(path)
            return AudioInfo(
                sample_rate=info.samplerate,
                num_channels=info.channels,
                duration=info.frames / info.samplerate,
            )


def load_random_segment(path: str, duration: float | None, sample_rate: int):
    info = get_audio_info(path)
    if _USE_TORCHCODEC:
        decoder = _TORCHCODEC_DECODER(path)
        if duration is None:
            duration = decoder.metadata.duration_seconds_from_header
            start = 0
        else:
            start = random.random() * (decoder.metadata.duration_seconds_from_header - duration)
        waveform = decoder.get_samples_played_in_range(start, start + duration).data
    else:
        if duration is None:
            duration = info.duration
            num_frames = -1
            start = 0
        else:
            num_frames = int(info.sample_rate * duration)
            num_total_frames = int(info.sample_rate * info.duration)
            start = random.randint(0, num_total_frames - num_total_frames)

        try:
            waveform, _ = torchaudio.load(
                path,
                start,
                num_frames=num_frames,
            )
        except Exception:
            if not _USE_SOUNDFILE:
                raise
            frames = -1 if num_frames < 0 else num_frames
            waveform, _ = sf.read(
                path,
                start=start,
                frames=frames,
                dtype="float32",
                always_2d=True,
            )
            waveform = torch.from_numpy(waveform).transpose(0, 1)

    if info.sample_rate != sample_rate:
        waveform = resample(waveform, info.sample_rate, sample_rate)

    return waveform
# EOF
