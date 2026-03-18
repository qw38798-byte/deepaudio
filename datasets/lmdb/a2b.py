import lmdb
import yaml
import random
import pickle
from pathlib import Path
from typing import Tuple, Dict, Literal

from torch import nn, Tensor
from torch.utils.data import Dataset

from deepaudio.environ import A2B_WORKSPACE


class A2B(Dataset):
    """
    Base metadata configuration class defining core dataset parameters.
    """
    _verbose: bool = True

    def __init__(
        self,
        dataset_dir: Path = f"{A2B_WORKSPACE}/a2b",
        dataset_list: Tuple[Dataset, ...] = None,
        subset: Literal["train", "test"] = "train",
    ):
        self.dataset_dir = dataset_dir

        # Initialize LMDB environment for efficient data access
        self.env = lmdb.Environment(
            str(self.dataset_dir).encode(),
            # max_readers=self.max_readers,  # Commented out to use default
            readonly=True,  # Read-only access for safety
            lock=False      # Disable locking for better performance
        )
        self.txn = self.env.begin()  # Begin transaction

        self.dataset_dir = Path(self.dataset_dir)

        # Load main configuration file
        with open(self.dataset_dir / "config.yaml", "r") as f:
            self.config = yaml.safe_load(f)

        self.segment_len = int(self.config["sample_rate"] * self.config["duration"])
        self.subset = subset
        self.hybrid = dataset_list is not None

        # Load dataset profiles (metadata about available samples)
        if self.hybrid:
            self.dataset_list = sorted(dataset_list)
            self.dataset_to_index = {
                dataset: i for i, dataset in enumerate(self.dataset_list)
            }
            self.profiles_dict: Dict[str, Dict[str, Dict[str, int]]] = {}

            for dataset in self.dataset_list:
                profile_path = self.dataset_dir / f"{dataset}.yaml"
                with open(profile_path, "r") as f:
                    self.profiles_dict[dataset] = yaml.safe_load(f)

            # Create sorted list of all available track names
            self.subset_keys = {
                dataset: list(self.profiles_dict[dataset][subset].keys())
            for dataset in dataset_list}
        else:
            profile_path = self.dataset_dir / f"{self.dataset_dir.stem}.yaml"

            with open(profile_path, "r") as f:
                self.profiles: Dict[str, Dict[str, int]] = yaml.safe_load(f)

            self.subset_keys = list(self.profiles[subset].keys())

        # Private class attributes
        self._ext = "mp3"  # Default audio file extension for export
        self._iters = 100_000  # Number of iterations per epoch

    def __len__(self):
        return self._iters

    def debug(self):
        self._verbose = True
        return self

    def _print(self, *args, **kwargs):
        """Conditional print function, outputs logs only when verbose=True"""
        if self._verbose:
            print(*args, **kwargs)

    def _get(self, key: str) -> Tensor:
        """
        Retrieve audio data from LMDB using the given key.

        Args:
            key: String key to look up in the database

        Returns:
            Deserialized audio tensor
        """
        value = self.txn.get(key.encode())
        if value is None:
            self._print(key)  # Log missing key
        return pickle.loads(value)

    def _match(self, waveform: Tensor):
        if waveform.size(-1) < self.segment_len:
            waveform = nn.functional.pad(waveform, (0, self.segment_len - waveform.size(-1)))
        return waveform

    def _getitem(self, _):
        subset = self.subset
        name = random.choice(self.subset_keys)
        index = random.choice(range(self.profiles[subset][name]))
        key = f"{subset}_{name}_{index:04d}"
        ambisonic = self._get(f"{key}_ambisonic")
        binaural = self._get(f"{key}_binaural")
        return ambisonic, binaural

    def _getitem_hybrid(self, _):
        dataset = random.choice(list(self.profiles_dict.keys()))
        subset = self.subset
        name = random.choice(self.subset_keys[dataset])
        index = random.choice(range(self.profiles_dict[dataset][subset][name]))
        key = f"{subset}_{name}_{index:04d}"
        ambisonic = self._get(f"{key}_ambisonic")
        binaural = self._get(f"{key}_binaural")
        return ambisonic, binaural, self.dataset_to_index[dataset]

    def __getitem__(self, index):
        if self.hybrid:
            return self._getitem_hybrid(index)
        else:
            return self._getitem(index)
# EOF