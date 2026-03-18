from pathlib import Path
from typing import List, Optional, Dict, TypeAlias, Literal

from torch import Tensor

from ..environ import MUSDBHQ_DATASET_DIR
from ..utils.io import load

Source: TypeAlias = Literal["bass", "drums", "other", "vocals", "mixture"]
Sources: TypeAlias = List[Source]


def musdb_hq(
    sample_rate: Optional[int] = None,
    num_channels: Optional[int] = None,
    frame_offset: int = 0,
    num_frames: int = -1,
    backend: Optional[str] = None,
    normalize: bool = True,
    channels_first: bool = True,
    channel_mode: str = "average",
    sources: Sources = ["bass", "drums", "other", "vocals", "mixture"],
) -> Dict[str, Tensor]:
    root = f"{MUSDBHQ_DATASET_DIR}/musdb18hq/train"
    waveform_dict = {}
    for source in sources:
        path = Path(root) / "Actions - One Minute Smile" / f"{source}.wav"
        waveform_dict[source], _ = load(
            path,
            sample_rate=sample_rate,
            num_channels=num_channels,
            frame_offset=frame_offset,
            num_frames=num_frames,
            backend=backend,
            normalize=normalize,
            channels_first=channels_first,
            channel_mode=channel_mode,
        )
    return waveform_dict
# EOF