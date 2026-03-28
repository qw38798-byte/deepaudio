import pickle
from typing import Dict

import torch
from torch import Tensor
from tqdm import tqdm

from deepaudio.datasets.vctk import VCTK
from deepaudio.environ import VCTK_DATASET_DIR

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry


Profile = Dict[str, int]


@ProcessorRegistry.register(DatasetName.VCTK)
class VCTKProcessor(DatasetProcessor):
    @torch.inference_mode()
    def process(
        self,
        dataset_dir: str = VCTK_DATASET_DIR,
        *,
        start_index: int = 0,
        device: str = "cuda",
    ):
        dataset = VCTK(dataset_dir=dataset_dir)

        with self.base.create_env(readonly=False) as env:
            profile: Profile = {}
            txn = env.begin(write=True)

            for track in tqdm(dataset[start_index:], total=len(dataset) - start_index):
                waveform, sr, txt, speaker, filename = track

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