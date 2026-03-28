import lmdb
import pickle
import random

from torch.utils.data import Dataset
from typing import Tuple
from dataclasses import dataclass
from deepaudio.utils.types import LabelName


@dataclass(eq=False)
class DAC(Dataset):
    label_list: Tuple[LabelName] = (LabelName.BASS, LabelName.DRUMS, LabelName.OTHER, LabelName.VOCALS)
    dataset_dir: str = "/mnt/pami14/zhuyin/workspace/lmdb/dac"
    def __post_init__(
        self,
    ):
        super().__init__()
        self.env = lmdb.open(self.dataset_dir.encode(), readonly=True)
        self.txn = self.env.begin()

        self.default_dict = lambda :{ label: 0 for label in (*self.label_list, "mix") }

        self.label_to_index = { label: i for i, label in enumerate(self.label_list) }

        self.statics = dict()
        self.num_segments = self.init_statics()
        self.name_list = sorted(self.statics.keys())

    def __len__(self):
        return self.num_segments // len(self.label_list)

    def init_statics(self):
        cursor = self.txn.cursor()
        num_segments = 0
        for key, _ in cursor:
            key: str = key.decode()
            name, label, _ = key.split("_")

            if name not in self.statics.keys():
                self.statics[name] = self.default_dict()
            else:
                self.statics[name][label] += 1

            num_segments += 1
        return num_segments

    def __getitem__(self, index: int):
        name = random.sample(self.name_list, 1)[0]
        label = random.sample(self.label_list, 1)[0]
        id = random.sample(range(self.statics[name]["mix"]), 1)[0]
        sample_dict = {label: dict() for label in self.label_list}

        key = f"{name}_{label}_{id:04d}"
        # print(key)
        value = self.txn.get(key.encode())
        sample_dict = pickle.loads(value)
        target_codes = sample_dict["codes"]

        key = f"{name}_mix_{id:04d}"
        # print(key)
        value = self.txn.get(key.encode())
        sample_dict = pickle.loads(value)
        mix_codes = sample_dict["codes"]

        return mix_codes, target_codes, self.label_to_index[label]
# EOF