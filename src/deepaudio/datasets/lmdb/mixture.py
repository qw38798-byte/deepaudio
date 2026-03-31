import torch
import torchaudio
import random
from pathlib import Path

from torch import Tensor
from typing import Tuple, List, Optional

from deepaudio.environ import DEFAULT_WORKSPACE
from deepaudio.module.audio import AudioAugment
from .types import StemName, LabelName, DatasetName, stem_to_labels
from .base import Base


class Mixture(Base):
    """
    Advanced LMDB dataset class for Music Source Separation (MSS) tasks.

    Extends the base class to support multi-stem audio mixing, target-specific
    augmentation, and dynamic stem combination for training MSS models.

    This class is designed for tasks where you need to:
        - Mix multiple audio stems into a single mixture
        - Extract specific target stems from the mixture
        - Apply different augmentations to targets vs. input mixtures

    New Args:
        - target_list: List of StemName types that can be used as separation targets
        - stems_range: Range of number of stems to mix (int or tuple for min/max)
        - mix_augment: Augment object for augmenting mixtures
    """
    UDF: int = -1 # Undefined

    def __init__(
        self,
        num_channels: int = 2,
        dataset_dir: Path = f"{DEFAULT_WORKSPACE}/lmdb",
        dataset_list: Tuple[DatasetName] = (DatasetName.MUSDB_HQ, DatasetName.RAWSTEMS),
        augment: AudioAugment = None,
        target_list: List[StemName] = (
            StemName.VOCALS,
            StemName.BASS,
            StemName.RHYTHM,
        ),
        stems_range: int | Tuple[int] = (2, 6),  # Mix between 2-5 stems
        mix_augment: Optional[AudioAugment] = None,
    ):

        super().__init__(num_channels, dataset_dir, dataset_list, augment)

        self.target_list = target_list

        if isinstance(stems_range, int):
            stems_range = (1, stems_range + 1)
        self.stems_range = range(*stems_range)

        if mix_augment is None:
            mix_augment = AudioAugment()

        self.mix_augment = mix_augment

        # Build reverse lookup: label -> list of track names containing that label
        if self.target_list is not None:
            self.label_to_name_list = {label: [] for label in LabelName}
            for name in self.name_list:
                for label in list(self.profiles[name].keys()):
                    if self.profiles[name][label] > 0:
                        self.label_to_name_list[LabelName.get(label)].append(name)

        # Setup stem mappings
        self.target_list = sorted(self.target_list)
        self.stem_list = sorted([stem for stem in StemName])
        self.stem_to_index = {stem: i for i, stem in enumerate(self.stem_list)}

    def _choice_tracks(self, n_stems: int):
        """
        Get multiple random tracks with their corresponding stem labels.

        Args:
            n_stems: Number of stems to retrieve

        Returns:
            Tuple of (track_list, label_list) where each contains n_stems items
        """
        track_list = []
        label_list = []

        while len(track_list) < n_stems:
            track, label = self._choice_track()
            track_list.append(track)
            label_list.append(StemName.get(label))

        return track_list, label_list

    def _stem_to_tensor(self, stem_list: List[StemName]):
        """
        Convert list of StemName labels to tensor of indices.
        """
        index_list = [self.stem_to_index.get(stem, self.UDF) for stem in stem_list]
        return torch.tensor(index_list, dtype=torch.int)

    def _augment(self, tracks: Tensor):
        """
        Apply augmentation to each track individually.

        Target augmentation is typically lighter (e.g., Codec) since these are
        the clean reference signals we want to separate.

        Args:
            tracks: Tensor of shape (n_tracks, channels, time)

        Returns:
            Augmented tracks tensor of same shape
        """
        track_list = []
        for x in tracks:
            track_list.append(self.augment.forward(x))
        return torch.stack(track_list)

    def _mix_augment(self, tracks: Tensor):
        """
        Apply input-specific augmentation to each track individually.

        Input augmentation is typically heavier (e.g., Noise) to simulate real-world degraded audio.

        Args:
            tracks: Tensor of shape (n_tracks, channels, time)

        Returns:
            Augmented tracks tensor of same shape
        """
        track_list = []
        for x in tracks:
            track_list.append(self.mix_augment.forward(x))
        return torch.stack(track_list)

    def _find(self):
        """
        Find and retrieve a specific target stem from the dataset.

        Uses the label_to_name_list mapping for efficient target-specific sampling.

        Returns:
            Tuple of (waveform_tensor, stem_enum)
        """
        # Randomly select a target stem type
        target = random.choice(self.target_list)

        # Get all possible labels for this stem type
        label_list = stem_to_labels(target)
        label = random.choice(label_list)

        # Get a track name that contains this label
        name = random.choice(self.label_to_name_list[label])
        waveform = self._load_track(name, label)

        return waveform, StemName.get(label)

    @torch.no_grad()
    def __getitem__(self, _):
        """
        Generate a single training sample for Music Source Separation.

        Creates a mixture by combining multiple stems, then provides both the
        mixture and the isolated target stem for training.

        Process:
        1. Select target stem from target_list
        2. Add (n_stems-1) additional random stems
        3. Apply different augmentations to targets vs others
        4. Mix all stems to create input mixture
        5. Sum target stems to create separation target

        Args:
            _: Index (ignored, uses random sampling)

        Returns:
            mix (Tensor): Mixed audio signal of shape (channels, time)
            target (Tensor): Isolated target stem(s) of shape (channels, time)
            stem_index (int): Index of target stem type for classification
        """
        # Randomly decide how many stems to mix
        n_stems = random.choice(self.stems_range)

        # Get one target stem (what we want to separate)
        target, stem = self._find()

        # Get additional stems to create mixture complexity
        track_list, stem_list = self._choice_tracks(n_stems - 1)
        track_list.append(target)
        stem_list.append(stem)

        # Create stem index for target identification
        stem_index = self.stem_to_index[stem]

        label = self._stem_to_tensor(stem_list)  # Shape: (n,)
        mask = (label == stem_index)  # Boolean mask for target stems
        assert mask.any(), "Target stem must be present in mixture"

        tracks = torch.stack(track_list)  # Shape: (n, channels, time)

        # Separate target stems from other stems
        targets = tracks[mask]   # Target stem(s): (n_target, channels, time)
        others = tracks[~mask]   # Other stems: (n_other, channels, time)

        # Apply different augmentation strategies
        target = self._augment(targets).sum(dim=0)  # Light augmentation for clean targets

        if len(others) > 0:
            other = self._mix_augment(others).sum(dim=0)  # Heavy augmentation for mixture
        else:
            other = 0

        # Create final mixture and target
        mix = target + other    # Sum all stems: (channels, time)

        return mix, target, stem_index

    def export(self, save_dir: Path = None):
        """
        Export a sample mixture and target pair for inspection/debugging.

        Saves both the mixed audio and the isolated target stem to disk
        for manual verification of the data generation process.

        Args:
            save_dir: Directory to save exported files (defaults to "assets/lmdb")
        """
        if save_dir is None:
            save_dir = "assets/lmdb/mixture"

        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)

        # Generate one sample
        mix, target, label = self[0]
        print(self.stem_list[label])

        # Save mixture and target with descriptive filenames
        torchaudio.save(
            f"{save_dir}/mixture.{self._ext}",
            mix,
            self.config["sample_rate"]
        )
        torchaudio.save(
            f"{save_dir}/{self.stem_list[label]}.{self._ext}",
            target,
            self.config["sample_rate"]
        )
# EOF