import pickle
from typing import Dict

import torch
from torch import Tensor
from torchaudio.datasets import MUSDB_HQ
from tqdm import tqdm

from deepaudio.environ import MUSDBHQ_DATASET_DIR

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry


Profile = Dict[str, Dict[str, int]]


@ProcessorRegistry.register(DatasetName.MUSDB_HQ)
class MUSDBHQProcessor(DatasetProcessor):
    @torch.inference_mode()
    def process(
        self,
        dataset_dir: str = MUSDBHQ_DATASET_DIR,
        subset: str = "train",
        *,
        device: str = "cuda",
    ):
        dataset = MUSDB_HQ(dataset_dir, subset=subset)
        label_list = dataset.sources

        with self.base.create_env(readonly=False) as env:
            profile: Profile = {}
            txn = env.begin(write=True)

            for track in tqdm(dataset):
                waveforms, sr, num_frames, name = track

                if name in self.base.profile.keys():
                    print(f"Skip {name}: {self.base.profile[name]}")
                    continue

                profile[name] = {}

                waveforms: Tensor = waveforms.to(device)
                waveforms = self.resample(waveforms, sr)

                for i, label in enumerate(label_list):
                    waveform = waveforms[i]  # num_channels, num_frames
                    waveform, _ = self.sad(waveform)  # (num_channels, num_chunks, win_length)
                    segments = waveform.unbind(dim=1)  # [(c t)]

                    for n, seg in enumerate(segments):
                        value = pickle.dumps(seg.cpu())
                        txn.put(f"{name}_{label}_{n}".encode(), value)

                    profile[name][label] = len(segments)

            txn.commit()
            self.base.update_profile(profile)
# EOF