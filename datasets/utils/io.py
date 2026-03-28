import random
from dataclasses import dataclass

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
except ImportError:
    import torchaudio
    _USE_TORCHCODEC = False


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
        info = torchaudio.info(path)
        return AudioInfo(
            sample_rate=info.sample_rate,
            num_channels=info.num_channels,
            duration=info.num_frames / info.sample_rate,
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

        waveform, _ = torchaudio.load(
            path,
            start,
            num_frames=num_frames
        )

    if info.sample_rate != sample_rate:
        waveform = resample(waveform, info.sample_rate, sample_rate)

    return waveform
# EOF