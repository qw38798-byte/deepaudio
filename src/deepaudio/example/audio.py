from pathlib import Path
from typing import Optional

from ..utils.io import load


_CURRENT_DIR = Path(__file__).parent
_COLOR_YOUR_NIGHT_PATH = _CURRENT_DIR / "assets" / "Atlus Sound Team-Color Your Night.mp3"


def color_your_night(
    *,
    sample_rate: Optional[int] = None,
    num_channels: Optional[int] = None,
    frame_offset: int = 0,
    num_frames: int = -1,
    backend: Optional[str] = None,
    normalize: bool = True,
    channels_first: bool = True,
    channel_mode: str = "average",
):
    """
    Load `Atlus Sound Team - Color Your Night.mp3`.

    This is a convenience wrapper around `deepaudio.load` with a fixed `uri`.
    All arguments are the same as `load(...)` except `uri`.
    """
    return load(
        _COLOR_YOUR_NIGHT_PATH,
        sample_rate=sample_rate,
        num_channels=num_channels,
        frame_offset=frame_offset,
        num_frames=num_frames,
        backend=backend,
        normalize=normalize,
        channels_first=channels_first,
        channel_mode=channel_mode,
    )


# EOF
