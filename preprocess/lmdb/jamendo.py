import pickle
from typing import Dict

import torch
from torch import Tensor
from tqdm import tqdm

from deepaudio.datasets.jamendo import JAMENDO
from deepaudio.environ import JAMENDO_DATASET_DIR

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry


Profile = Dict[str, int]


@ProcessorRegistry.register(DatasetName.JAMENDO)
class JAMENDOProcessor(DatasetProcessor):
    @torch.inference_mode()
    def process(
        self,
        dataset_dir: str = JAMENDO_DATASET_DIR,
        *,
        start_subset_index: int = 0,
        device: str = "cuda",
    ):
        dataset = JAMENDO(dataset_dir=dataset_dir)

        with self.base.create_env(readonly=False) as env:
            profile: Profile = {}

            pbar = tqdm(range(start_subset_index, dataset.num_subsets))
            for subset_index in pbar:
                txn = env.begin(write=True)

                if subset_index > 0:
                    start_index = dataset.prefix_counts[subset_index - 1]
                else:
                    start_index = 0
                end_index = dataset.prefix_counts[subset_index]

                pbar.set_description(f"Subset")

                for i in range(start_index, end_index):
                    pbar.set_postfix(cur=i - start_index, total=end_index - start_index)
                    waveform, sr, subset, filename = dataset[i]

                    name = subset + "/" + filename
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