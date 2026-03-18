from pathlib import Path
from typing import Literal

import torchaudio
from torch.utils.data import Dataset

from deepaudio.environ import A2B_DATASET_DIR
from deepaudio.utils.helper.ambisonic import scale_binaural


class BTPAB(Dataset):
    """
    ambisonic: H3-VR
    binaural: Neumann KU100
    """
    def __init__(
        self,
        dataset_dir: Path = A2B_DATASET_DIR,
        subset: Literal["train", "test"] = "train",
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "btpab" / subset

        ambisonic_files = list((self.dataset_dir / "ambisonic").iterdir())
        binaural_files = list((self.dataset_dir / "binaural").iterdir())
        assert len(ambisonic_files) == len(binaural_files)

        self.ambisonic_files = sorted(ambisonic_files)
        self.binaural_files = sorted(binaural_files)

    def __len__(self):
        return len(self.ambisonic_files)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))

        index = index % len(self)

        ambisonic_path = self.ambisonic_files[index]
        ambisonic_name = ambisonic_path.stem.split("-")[-1]
        ambisonic, sr = torchaudio.load(ambisonic_path)
        assert sr == 48000

        binaural_path = self.binaural_files[index]
        binaural_name = binaural_path.stem.split("-")[-1]
        assert ambisonic_name == binaural_name
        binaural, sr = torchaudio.load(binaural_path)
        assert sr == 48000

        return ambisonic, binaural, ambisonic_name

    def export(self, save_dir: Path = None, index: int = 0):
        if save_dir is None:
            save_dir = "examples/"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        ambisonic, binaural, name = self[index]
        binaural, binaural_scale = scale_binaural(binaural)

        torchaudio.save(
            f"{save_dir}/{name}_scale={binaural_scale:.2f}.wav",
            binaural, sample_rate=48000
        )
# EOF