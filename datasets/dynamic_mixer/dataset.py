import random
from typing import List, Dict, Any
from pathlib import Path

import torch
import torchaudio
from torch import Tensor
from torch.utils.data import Dataset

from deepaudio.module.audio import AudioAugment

from ..utils import SegmentMixin
from ..musdb_hq import MUSDB_HQ
from ..rawstems import RawStemsTrain
from .types import PrimaryStem, DatasetName, PRIMARY_TO_DATASETS, PRIMARY_TO_SUB


DEFAULT_SOURCES = list(PrimaryStem)
DEFAULT_TARGETS = [PrimaryStem.VOCALS, PrimaryStem.BASS, PrimaryStem.RHYTHM]


class DynamicMixer(SegmentMixin, Dataset):
    """
    Dynamic audio mixture dataset for music source separation.
    
    This dataset dynamically generates training samples by:
    1. Randomly selecting audio sources from multiple datasets
    2. Mixing them with configurable strategies
    3. Applying audio augmentations to both mixtures and targets
    
    The dataset supports both conditional (single target) and unconditional
    (multiple targets) separation tasks.
    
    Attributes:
        num_channels (int): Number of audio channels (1 for mono, 2 for stereo)
        sample_rate (int): Audio sampling rate in Hz
        duration (float): Duration of each audio segment in seconds
        sources (List[PrimaryStem]): Available audio source types for mixing
        targets (List[PrimaryStem]): Target source types to separate
        datasets (Dict[DatasetName, Any]): Loaded source datasets
        conditional (bool): Whether to use conditional separation mode
        steps_per_epoch (int): Virtual dataset length for training iteration
    """

    def __init__(
        self,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 2.,
        sources: List[PrimaryStem] = DEFAULT_SOURCES,
        targets: List[PrimaryStem] = DEFAULT_TARGETS,
        datasets: List[DatasetName] = [DatasetName.RAWSTEMS, DatasetName.MUSDBHQ],
        mixture_augment: AudioAugment = None,
        target_augment: AudioAugment = None,
        conditional: bool = False,
        max_tracks_per_primary: int = 1,
        min_primaries: int = None,
        max_primaries: int = None,
        enable_grad: bool = False,
        steps_per_epoch: int = 10_000,
    ):
        """
        Initialize the DynamicMixer dataset.
        
        Args:
            num_channels: Number of audio channels (default: 2 for stereo)
            sample_rate: Audio sampling rate in Hz (default: 44100)
            duration: Duration of audio segments in seconds (default: 2.0)
            sources: List of source types available for mixing (default: all PrimaryStem types)
            targets: List of target source types to separate (default: vocals, bass, rhythm)
            datasets: Source datasets to use (default: RawStems and MUSDB-HQ)
            mixture_augment: Audio augmentation pipeline for mixture (default: None)
            target_augment: Audio augmentation pipeline for targets (default: None)
            conditional: Enable conditional separation mode (default: False)
            max_tracks_per_primary: Maximum tracks to mix per source type (default: 1)
            min_primaries: Minimum number of sources in a mixture (default: targets + 1)
            max_primaries: Maximum number of sources in a mixture (default: None = all sources)
            enable_grad: Enable gradients for augmentations (default: False)
            steps_per_epoch: Virtual dataset size for training epochs (default: 100,000)
        
        Raises:
            AssertionError: If fewer than 2 source types are provided
        """
        # Audio configuration
        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration

        # Source and target configuration
        self.sources = sorted(sources)
        assert len(self.sources) > 1, "At least 2 source types required for mixing"
        self.targets = sorted(targets)

        # Initialize source datasets
        self.datasets: Dict[DatasetName, Any] = self._init_datasets(datasets)

        # Augmentation configuration
        self.mix_augment = mixture_augment
        self.target_augment = target_augment
        self.inference_mode = not enable_grad  # Control gradient flow in augmentations

        # Conditional separation setup
        if conditional:
            # Create mapping from target source to index for conditional training
            self.target_primary_to_index = {
                primary: i
                for i, primary in enumerate(self.targets)
            }

        self.conditional = conditional

        # Mixing strategy configuration
        self.max_tracks_per_primary = max_tracks_per_primary

        if min_primaries is None:
            # Mix one another source at least
            if self.conditional:
                min_primaries = 2
            else:
                min_primaries = len(self.targets) + 1
        self.min_primaries = min_primaries

        # Set maximum primaries if not specified
        if max_primaries is None:
            # Mix all sources at most.
            max_primaries = len(self.sources)
        self.max_primaries = max_primaries

        # Training configuration
        self.steps_per_epoch = steps_per_epoch

    def _init_datasets(self, dataset_names: List[DatasetName]) -> Dict[DatasetName, Any]:
        """
        Initialize source datasets with consistent parameters.
        
        Args:
            dataset_names: List of dataset identifiers to initialize
            
        Returns:
            Dictionary mapping dataset identifiers to initialized dataset objects
        """
        kwargs = dict(
            num_channels=self.num_channels,
            sample_rate=self.sample_rate,
            duration=self.duration,
        )
        datasets = {}

        for dataset_name in dataset_names:
            match dataset_name:
                case DatasetName.RAWSTEMS:
                    dataset = RawStemsTrain(**kwargs)
                case DatasetName.MUSDBHQ:
                    dataset = MUSDB_HQ(subset="train", **kwargs)
                case _:
                    raise ValueError(f"Unknown dataset type: {dataset_name}")

            datasets[dataset_name] = dataset

        return datasets

    def to_readable_label(self, label_index: Tensor):
        return ",".join([self.targets[i] for i in label_index])

    def _primary_to_index_for_musdbhq(self, primary: PrimaryStem) -> int:
        """
        Map primary source type to MUSDB-HQ dataset index.
        
        MUSDB-HQ stores sources in the order: ["bass", "drums", "other", "vocals"]
        
        Args:
            primary: Primary source type to map
            
        Returns:
            Index of the source in MUSDB-HQ tensors
        """
        match primary:
            case PrimaryStem.VOCALS:
                return 3
            case PrimaryStem.BASS:
                return 0
            case PrimaryStem.RHYTHM:
                return 1
            case _:
                return 2  # "other" category

    def random_choice_once(self, primary: PrimaryStem) -> Tensor:
        """
        Randomly select a single track of specified source type.
        
        This method selects a random dataset that contains the requested source type,
        then randomly selects a track from that dataset.
        
        Args:
            primary: Source type to select
            
        Returns:
            Audio waveform tensor of shape (channels, samples)
            
        Raises:
            RuntimeError: If no valid waveform can be found after recursive attempts
        """
        # Get datasets that contain this source type
        dataset_names = PRIMARY_TO_DATASETS[primary]
        dataset_name = random.choice(dataset_names)
        dataset = self.datasets[dataset_name]

        # Dataset-specific track selection logic
        match dataset_name:
            case DatasetName.RAWSTEMS:
                dataset: RawStemsTrain
                sub = random.choice(PRIMARY_TO_SUB[primary])
                waveform, *_ = dataset._random_choice(sub)

            case DatasetName.MUSDBHQ:
                index = random.randrange(len(dataset))
                waveform, *_ = dataset[index]
                # Extract specific source from MUSDB-HQ multi-source tensor
                waveform = waveform[self._primary_to_index_for_musdbhq(primary)]

        # Recursively retry if waveform is None
        if waveform is None:
            return self.random_choice_once(primary)

        return waveform

    def random_choice(self, primary: PrimaryStem) -> Tensor:
        """
        Randomly select and mix multiple tracks of specified source type.
        
        This method can create more complex source signals by mixing multiple
        tracks of the same source type, simulating scenarios like multiple
        vocalists or layered instruments.
        
        Args:
            primary: Source type to select and mix
            
        Returns:
            Mixed audio waveform tensor
        """
        num_tracks = random.randint(1, self.max_tracks_per_primary)
        waveform = 0

        for _ in range(num_tracks):
            waveform += self.random_choice_once(primary)

        return waveform

    def _apply_target_augment(self, waveform: Tensor) -> Tensor:
        """
        Apply target-specific audio augmentation.
        
        Args:
            waveform: Input audio tensor
            
        Returns:
            Augmented audio tensor
        """
        if self.target_augment is None:
            return waveform
        else:
            with torch.inference_mode(self.inference_mode):
                return self.target_augment(waveform)

    def _apply_mix_augment(self, waveform: Tensor) -> Tensor:
        """
        Apply mixture-specific audio augmentation.
        
        Args:
            waveform: Input audio tensor
            
        Returns:
            Augmented audio tensor
        """
        if self.mix_augment is None:
            return waveform
        else:
            with torch.inference_mode(self.inference_mode):
                return self.mix_augment(waveform)

    def __getitem__(self, _) -> tuple:
        """
        Generate a training sample (mixture, target[s]).
        
        The method dynamically creates a mixture by:
        1. Randomly selecting target sources
        2. Adding additional background sources
        3. Applying augmentations
        4. Returning appropriate format based on conditional mode
        
        Args:
            _: Index parameter (ignored, samples are generated dynamically)
            
        Returns:
            For conditional mode: (mixture, target, target_index)
            For unconditional mode: (mixture, stacked_targets)
        """
        # Determine number of sources in this mixture
        num_primaries = random.randint(self.min_primaries, self.max_primaries)

        # Select target sources based on mode
        if self.conditional:
            # Single target for conditional separation
            target_primaries = random.choices(self.targets, k=1)
        else:
            # All targets for unconditional separation
            target_primaries = self.targets

        # Generate target waveforms with augmentation
        target_dict = {}
        for target_primary in target_primaries:
            target_dict[target_primary] = self._apply_target_augment(
                self.random_choice(target_primary)
            )

        # Add background sources (non-target sources)
        excluded_primaries = list(target_dict.keys())
        other_primaries = []

        while len(other_primaries) < num_primaries - len(target_dict):
            primary = random.choice(self.sources)
            if primary in excluded_primaries:
                continue
            excluded_primaries.append(primary)
            other_primaries.append(primary)

        # Mix background sources
        other_waveform = 0
        for primary in other_primaries:
            other_waveform += self.random_choice(primary)
        other_waveform = self._apply_target_augment(other_waveform)

        # Create final mixture
        mixture = sum(target_dict.values()) + other_waveform
        mixture = self._apply_mix_augment(mixture)

        # Return format based on conditional mode
        if self.conditional:
            assert len(target_primaries) == 1
            return mixture, target_dict[target_primaries[0]], self.target_primary_to_index[target_primaries[0]]
        else:
            return mixture, torch.stack([
                target_dict[primary] for primary in self.targets
            ])

    def __len__(self) -> int:
        """
        Get the virtual length of the dataset.
        
        Since samples are generated dynamically, this returns a fixed
        number of steps per epoch for training iteration management.
        
        Returns:
            Number of steps per training epoch
        """
        return self.steps_per_epoch

    def export(self, save_dir: str = None) -> None:
        """
        Export sample audio files for inspection and debugging.
        
        This method generates a sample from the dataset and saves the
        mixture and target(s) as MP3 files for manual verification.
        
        Args:
            save_dir: Directory to save exported audio files (default: "assets")
        """
        if save_dir is None:
            save_dir = "assets"

        save_dir: Path = Path(save_dir) / self.__class__.__name__
        save_dir.mkdir(parents=True, exist_ok=True)

        # Generate and save a sample
        if self.conditional:
            mixture, target, primary_index = self[0]
            primary = self.targets[primary_index]
            torchaudio.save(
                f"{save_dir}/{primary}.mp3",
                target,
                sample_rate=self.sample_rate
            )
        else:
            mixture, targets = self[0]
            for i, target in enumerate(targets):
                torchaudio.save(
                    f"{save_dir}/{self.targets[i]}.mp3",
                    target,
                    sample_rate=self.sample_rate
                )

        # Save the mixture
        torchaudio.save(
            f"{save_dir}/mixture.mp3",
            mixture,
            sample_rate=self.sample_rate
        )
# EOF