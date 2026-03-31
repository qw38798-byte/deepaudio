import random
from tqdm import tqdm
from pathlib import Path

import torch
import torchaudio

from .base import Base
from .types import LabelName


class Source(Base):
    """
    Audio dataset class based on LMDB storage for efficient audio data loading.

    Supports multiple dataset combinations, audio augmentation, dynamic sampling,
    and efficient random access through LMDB backend.
    """
    @torch.inference_mode()
    def __getitem__(self, _: int):
        """
        Get a single data sample with augmentation applied.

        Args:
            _: Index (ignored since we use random sampling)

        Returns:
            Tuple of (augmented_waveform, label_index)
        """
        waveform, label = self._choice_track()
        # Apply data augmentation
        waveform = self.augment.forward(waveform)
        return waveform, self.label_to_index[LabelName.get(label)]

    def export(self, save_dir: str = None, patience: int = 10):
        """
        Export sample audio files for each label to disk.

        Args:
            save_dir: Directory to save exported audio files
            patience: Number of attempts to find a sample for each label
        """
        if save_dir is None:
            save_dir = "assets/lmdb/source"

        save_dir: Path = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Initialize dictionary to store one waveform per label
        waveform_dict = {label: None for label in LabelName}

        # Try to find at least one sample for each label
        for label in tqdm(LabelName, "Loading waveforms"):
            self._print(f"Loading waveform of {label}...")
            cur_patience = patience

            while waveform_dict[label] is None and cur_patience > 0:
                name, label_list = self._choice()
                if label in label_list:
                    id = random.choice(range(self.profiles[name][label]))
                    key = f"{name}_{label}_{id}"
                    waveform_dict[label] = self._get(key)
                cur_patience -= 1

        # Save found waveforms to disk
        for label in tqdm(LabelName, "Saving waveforms"):
            if waveform_dict[label] is None:
                self._print(f"Not Found: {label}")
                continue

            waveform = waveform_dict[label]
            torchaudio.save(
                f"{save_dir}/{label}.{self._ext}",
                waveform,
                sample_rate=self.config["sample_rate"]
            )
# EOF