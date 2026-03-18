import math
from typing import Literal
from pathlib import Path

import torch
import torchaudio
from torch.utils.data import Dataset

from deepaudio.environ import A2B_DATASET_DIR

from .utils import scale_ambisonic, scale_binaural


class A2B(Dataset):
    """ 10-A2B-R1

    Attribute:
    - Environment: Semi-Anechoic
    - Content: Speech
    - AmbOrder (#Mic): 10(128)
    - Length (hr): 10.11
    - Offset (meters): 0.04

    Structure:
    - Session01
    - Session02
    - Session03
    - Session04
    - Session_Nearfield_Participants
    - Session_NearfieldTest (Test Only):
    """
    split_ratio = { "train": 0.85, "test": 0.15 }
    # in_out_scale: Tuple[float, float] = (4.0, 6.0)
    sample_rate: int = 48000
    def __init__(
        self,
        dataset_dir: str = A2B_DATASET_DIR,
        subset: Literal["train", "test"] = "train",
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "a2b" / "10-A2B-R1"
        self.subset = subset

        self.session_list = [
            "Session01",
            "Session02",
            "Session03",
            "Session04",
            "Session_Nearfield_Participants",
            "Session_NearfieldTest"
        ]

        self.session_list = sorted(self.session_list)

        tracks_dict = {session: [] for session in self.session_list}

        for session in self.session_list:
            for track_dir in (self.dataset_dir / session).iterdir():
                if track_dir.is_dir():
                    tracks_dict[session].append(track_dir)

            tracks_dict[session] = sorted(tracks_dict[session])

        self.tracks_dict = tracks_dict
        self.n_tracks_dict = {
            session: math.ceil(len(tracks) * self.split_ratio[subset])
            for session, tracks in tracks_dict.items()
        }
        self.n_tracks = torch.tensor(list(self.n_tracks_dict.values())).cumsum(dim=0)

    def __getitem__(self, index: int | slice):
        """
        Returns the ambisonic, binaural, ambisonic_scale, binaural_scale and name of the track at the given index.

        If the index is a slice, it returns a generator of the tracks in the given slice.

        Parameters
        ----------
        index : int or slice
            The index of the track to return.

        Returns
        -------
        ambisonic : torch.Tensor
            The ambisonic audio of the track.
        binaural : torch.Tensor
            The binaural audio of the track.
        ambisonics_scale : float
            The scaling factor for the ambisonic audio.
        binaural_scale : float
            The scaling factor for the binaural audio.
        name : str
            The name of the track.
        """
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))

        index = index % len(self)

        session_index = torch.searchsorted(self.n_tracks, index)

        if index == self.n_tracks[session_index]:
            session_index += 1

        if session_index > 0:
            track_index = index - self.n_tracks[session_index - 1]
        else:
            track_index = index

        match self.subset:
            case "train":
                ...
            case "test":
                track_index = - track_index - 1

        track_dir: Path = self.tracks_dict[self.session_list[session_index]][track_index]

        ambisonics_path = track_dir / "ambisonics.wav"
        binaural_path = track_dir / "binaural.wav"

        ambisonics, sr = torchaudio.load(ambisonics_path, backend="soundfile")
        assert sr == self.sample_rate
        binaural, sr = torchaudio.load(binaural_path, backend="soundfile")
        assert sr == self.sample_rate
        ambisonics, ambisonics_scale = scale_ambisonic(ambisonics)
        binaural, binaural_scale = scale_binaural(binaural)
        name = Path(self.session_list[session_index]) / track_dir.name
        return ambisonics, binaural, ambisonics_scale, binaural_scale, str(name)

    def __len__(self):
        return self.n_tracks[-1].item()

    def export(self, save_dir: Path = None):
        if save_dir is None:
            save_dir = "examples/10-A2B-R1"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        index_list = [0] + self.n_tracks[:-1].tolist()
        for i, index in enumerate(index_list):
            _, binaural, _, binaural_scale, _ = self[index]
            torchaudio.save(
                f"{save_dir}/{self.session_list[i]}_scale={binaural_scale:.2f}.wav",
                binaural, sample_rate=self.sample_rate
            )
# EOF