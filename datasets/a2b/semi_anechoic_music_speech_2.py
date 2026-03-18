import math
from typing import Literal
from pathlib import Path

import torchaudio
from torch.utils.data import Dataset

from deepaudio.environ import A2B_DATASET_DIR
from .utils import scale_ambisonic, scale_binaural


class A2B(Dataset):
    """ 2-A2B-MP

    Attribute:
    - Environment: Semi-Anechoic
    - Content: Music and Speech
    - AmbOrder (#Mic): 2(8)
    - Length (hr): 6.53
    - Offset (meters): 0.0

    Structure:
    - 0000
    - ...
    - 0155
    """
    split_ratio = { "train": 0.85, "test": 0.15 }
    sample_rate: int = 48000
    def __init__(
        self,
        dataset_dir: str = A2B_DATASET_DIR,
        subset: Literal["train", "test"] = "train",
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "A2B" / "2-A2B-MP"
        self.subset = subset

        self.track_list = []
        for track_dir in self.dataset_dir.iterdir():
            if track_dir.is_dir():
                self.track_list.append(track_dir)

        self.n_tracks = math.ceil(len(self.track_list) * self.split_ratio[subset])

    def __getitem__(self, index: int):
        index = index % len(self)

        match self.subset:
            case "train":
                ...
            case "test":
                index = - index - 1

        track_dir = self.track_list[index]

        ambisonics_path = track_dir / "ambisonics.wav"
        binaural_path = track_dir / "binaural.wav"

        ambisonics, sr = torchaudio.load(ambisonics_path, backend="soundfile")
        assert sr == self.sample_rate
        binaural, sr = torchaudio.load(binaural_path, backend="soundfile")
        assert sr == self.sample_rate

        ambisonics, ambisonics_scale = scale_ambisonic(ambisonics)
        binaural, binaural_scale = scale_binaural(binaural)
        return ambisonics, binaural, ambisonics_scale, binaural_scale

    def __len__(self):
        return self.n_tracks

    def export(self, save_dir: Path = None):
        if save_dir is None:
            save_dir = "assets/a2b/semi_anechoic_music_speech_2"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        _, binaural, _, binaural_scale = self[0]
        torchaudio.save(
            f"{save_dir}/0000_scale={binaural_scale:.2f}.wav",
            binaural, sample_rate=self.sample_rate
        )
# EOF