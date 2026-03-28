from pathlib import Path
from typing import Literal

import torchaudio
from torch.utils.data import Dataset

from deepaudio.environ import A2B_DATASET_DIR
from deepaudio.utils.helper.ambisonic import scale_binaural


class URBAN(Dataset):
    """
    ambisonic: Core Sound TetraMic and Tascam DR-680 MkII
    binaural: HeadType acoustics HSU III.2 and SQobold
    """
    def __init__(
        self,
        dataset_dir: Path = A2B_DATASET_DIR,
        subset: Literal["train", "test"] = "train",
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "urban"
        self.subset = subset

        ambisonic_files = list((self.dataset_dir / "ambisonic").iterdir())
        binaural_files = list((self.dataset_dir / "binaural").iterdir())
        assert len(ambisonic_files) == len(binaural_files)

        self.milestone = int(len(ambisonic_files) * 0.85)

        self.ambisonic_files = sorted(ambisonic_files)
        self.binaural_files = sorted(binaural_files)

    def __len__(self):
        if self.subset == "train":
            return self.milestone
        else:
            return len(self.ambisonic_files) - self.milestone

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))

        index = index % len(self)
        if self.subset == "test":
            index += self.milestone
        ambisonic_path = self.ambisonic_files[index]
        ambisonic_name = ambisonic_path.stem[:-11]
        ambisonic, sr = torchaudio.load(ambisonic_path)
        assert sr == 48000

        binaural_path = self.binaural_files[index]
        binaural_name = binaural_path.stem[:-9]
        assert ambisonic_name == binaural_name
        binaural, sr = torchaudio.load(binaural_path)
        assert sr == 48000

        return ambisonic, binaural, ambisonic_name

    def export(self, save_dir: Path = None, index: int = 0):
        if save_dir is None:
            save_dir = "examples/"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        _, binaural, name = self[index]
        binaural, binaural_scale = scale_binaural(binaural)

        torchaudio.save(
            f"{save_dir}/{name}_scale={binaural_scale:.2f}.wav",
            binaural, sample_rate=48000
        )
# EOF