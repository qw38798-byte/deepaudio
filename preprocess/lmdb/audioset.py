import pickle
from typing import Dict, Literal

import torch
from torch import Tensor
from tqdm import tqdm

from deepaudio.datasets.audioset import AudioSet
from deepaudio.environ import AUDIOSET_DATASET_DIR

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry


Profile = Dict[str, int]


@ProcessorRegistry.register(DatasetName.AUDIOSET)
class AudioSetProcessor(DatasetProcessor):
    @torch.inference_mode()
    def process(
        self,
        dataset_dir: str = AUDIOSET_DATASET_DIR,
        subset: Literal["train", "validation"] = "train",
        *,
        start_index: int = 0,
        device: str = "cuda",
    ):
        dataset = AudioSet(
            dataset_dir=dataset_dir,
            subset=subset,
        )

        with self.base.create_env(readonly=False) as env:
            profile: Profile = {}
            txn = env.begin(write=True)

            for track in tqdm(dataset[start_index:], total=len(dataset) - start_index):
                waveform, sr, label_names, filename = track

                name = filename
                if name in self.base.profile.keys():
                    print(f"Skip {name}: {self.base.profile[name]}")
                    continue

                waveform: Tensor = waveform.to(device)
                waveform = self.resample(waveform, sr)
                segments = self.source_activity_detect(waveform)

                for n, seg in enumerate(segments):
                    value = pickle.dumps(seg.cpu())
                    txn.put(f"{name}_{n}".encode(), value)

                profile[name] = len(segments)

            txn.commit()
            self.base.update_profile(profile)
# EOF