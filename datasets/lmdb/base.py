import lmdb
import random
import pickle
from pathlib import Path

from torch import Tensor
from torch.utils.data import Dataset

from deepaudio.environ import DEFAULT_WORKSPACE


class Base(Dataset):
    def __init__(
        self,
        root: Path = f"{DEFAULT_WORKSPACE}/lmdb",
        num_channels: int = 2,
    ):
        self.root = Path(root)
        # Initialize LMDB environment for efficient data access
        self.env = lmdb.Environment(
            str(self.root).encode(),
            # max_readers=self.max_readers,  # Commented out to use default
            readonly=True,  # Read-only access for safety
            lock=False      # Disable locking for better performance
        )
        self.txn = self.env.begin()  # Begin transaction
        #
        self.num_channels = num_channels
        #
        self._verbose = False
        self._ext = "mp3"  # Default audio file extension for export
        self._iters = 100_000  # Number of iterations per epoch

    def debug(self):
        self._verbose = True
        return self

    def _print(self, *args, **kwargs):
        """Conditional print function, outputs logs only when verbose=True"""
        if self._verbose:
            print(*args, **kwargs)

    def _match_channels(self, waveform: Tensor):
        """
        Adjust audio channels to match the required number of channels.

        Args:
            waveform: Input audio tensor of shape (channels, samples)

        Returns:
            Audio tensor with the correct number of channels
        """
        match self.num_channels:
            case 1:
                # For mono output, randomly select one channel from input
                axis = random.choice(range(waveform.size(0)))
                return waveform[axis][None, ...]
            case _:
                if self.num_channels == waveform.size(0):
                    # Channels already match
                    return waveform
                else:
                    # Assume input is mono, repeat to create multi-channel
                    assert waveform.size(0) == 1
                    return waveform.repeat(self.num_channels, 1)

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

    def __len__(self):
        return self._iters

    # def _choice(self):
    #     """
    #     Randomly select a track name and its available labels.

    #     Returns:
    #         Tuple of (track_name, list_of_valid_labels)
    #     """
    #     name = random.choice(self.name_list)
    #     label_list = list(self.profiles[name].keys())
    #     # Filter out labels with zero samples
    #     valid_label_list = [label for label in label_list if self.profiles[name][label] > 0]

    #     # Log any invalid labels found
    #     if len(label_list) != len(valid_label_list):
    #         invalid_label_list = [label for label in label_list if self.profiles[name][label] == 0]
    #         self._print(f"Invalid label_list of {name}: {invalid_label_list}")

    #     assert len(valid_label_list) > 0, name
    #     return name, valid_label_list

#     def _choice_track(self):
#         """
#         Get a random track with random label selection.

#         Returns:
#             Tuple of (processed_waveform, label_string)
#         """
#         name, label_list = self._choice()
#         label = random.choice(label_list)
#         return self._load_track(name, label), label

#     def _load_track(self, name, label):
#         if label not in self.profiles[name].keys():
#             # "bass" -> "Bass"
#             assert label == LabelName.BASS
#             label = "Bass"

#         id = random.choice(range(self.profiles[name][label]))
#         key = f"{name}_{label}_{id}"
#         waveform = self._get(key)
#         return self._match_channels(waveform)


# class Base(_Base):
#     """
#     Base metadata configuration class defining core dataset parameters.
#     """
#     _verbose: bool = False

#     def __init__(
#         self,
#         dataset_dir: Path = f"{DEFAULT_WORKSPACE}/lmdb",
#         dataset_list: Tuple[DatasetName] = (DatasetName.MUSDB_HQ, DatasetName.RAWSTEMS),
#         augment: Augment = None,
#     ):
#         """
#         Initialize the Base metadata configuration class.

#         Args:
#             num_channels (int, optional): Number of audio channels. Defaults to 2.
#             dataset_dir (Path, optional): Root directory of the dataset. Defaults to f"{DEFAULT_WORKSPACE}/lmdb".
#             dataset_list (Tuple[DatasetName], optional): List of datasets to load. Defaults to (DatasetName.MUSDB_HQ, DatasetName.RAWSTEMS).
#             augment (AudioAugment, optional): Audio augmentation configuration. Defaults to None.

#         Note:
#             num_channels affects the channel count of the output audio tensor.
#             dataset_dir is the root directory of the dataset and is used to load the dataset configuration file and the dataset profiles.
#             dataset_list is a list of datasets to load and is used to load the dataset profiles.
#             augment is an optional parameter that can be used to specify the audio augmentation configuration.
#         """
#         self.dataset_dir = dataset_dir
#         self.dataset_list = dataset_list

#         if augment is None:
#             augment = Augment()

#         self.augment = augment

#         self.dataset_dir = Path(self.dataset_dir)

#         # Load main configuration file
#         with open(self.dataset_dir / "config.yaml", "r") as f:
#             self.config = yaml.safe_load(f)

#         # Load dataset profiles (metadata about available samples)
#         self.profiles: Dict[str, Dict[str, int]] = {}
#         for dataset in self.dataset_list:
#             self._print(f"Loading {dataset} status...")
#             profile_path = self.dataset_dir / f"{dataset}.yaml"
#             if profile_path.exists():
#                 with open(profile_path, "r") as f:
#                     self.profiles |= yaml.safe_load(f)
#             else:
#                 self._print(f"Skip: {dataset} status not found.")

#         # Create sorted list of all available track names
#         self.name_list = sorted(list(self.profiles.keys()))

#         # Create label to index mapping for classification tasks
#         self.label_to_index = {label: i for i, label in enumerate(LabelName)}

#         # Private class attributes
#         self._ext = "mp3"  # Default audio file extension for export
#         self._iters = 100_000  # Number of iterations per epoch

#     def __len__(self):
#         return self._iters

#     def debug(self):
#         self._verbose = True
#         return self

#     def _print(self, *args, **kwargs):
#         """Conditional print function, outputs logs only when verbose=True"""
#         if self._verbose:
#             print(*args, **kwargs)

#     def _match_channels(self, waveform: Tensor):
#         """
#         Adjust audio channels to match the required number of channels.

#         Args:
#             waveform: Input audio tensor of shape (channels, samples)

#         Returns:
#             Audio tensor with the correct number of channels
#         """
#         match self.num_channels:
#             case 1:
#                 # For mono output, randomly select one channel from input
#                 axis = random.choice(range(waveform.size(0)))
#                 return waveform[axis][None, ...]
#             case _:
#                 if self.num_channels == waveform.size(0):
#                     # Channels already match
#                     return waveform
#                 else:
#                     # Assume input is mono, repeat to create multi-channel
#                     assert waveform.size(0) == 1
#                     return waveform.repeat(self.num_channels, 1)

#     def _get(self, key: str) -> Tensor:
#         """
#         Retrieve audio data from LMDB using the given key.

#         Args:
#             key: String key to look up in the database

#         Returns:
#             Deserialized audio tensor
#         """
#         value = self.txn.get(key.encode())
#         if value is None:
#             self._print(key)  # Log missing key
#         return pickle.loads(value)

#     def _choice(self):
#         """
#         Randomly select a track name and its available labels.

#         Returns:
#             Tuple of (track_name, list_of_valid_labels)
#         """
#         name = random.choice(self.name_list)
#         label_list = list(self.profiles[name].keys())
#         # Filter out labels with zero samples
#         valid_label_list = [label for label in label_list if self.profiles[name][label] > 0]

#         # Log any invalid labels found
#         if len(label_list) != len(valid_label_list):
#             invalid_label_list = [label for label in label_list if self.profiles[name][label] == 0]
#             self._print(f"Invalid label_list of {name}: {invalid_label_list}")

#         assert len(valid_label_list) > 0, name
#         return name, valid_label_list

#     def _choice_track(self):
#         """
#         Get a random track with random label selection.

#         Returns:
#             Tuple of (processed_waveform, label_string)
#         """
#         name, label_list = self._choice()
#         label = random.choice(label_list)
#         return self._load_track(name, label), label

#     def _load_track(self, name, label):
#         if label not in self.profiles[name].keys():
#             # "bass" -> "Bass"
#             assert label == LabelName.BASS
#             label = "Bass"

#         id = random.choice(range(self.profiles[name][label]))
#         key = f"{name}_{label}_{id}"
#         waveform = self._get(key)
#         return self._match_channels(waveform)
# EOF