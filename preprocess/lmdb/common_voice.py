import pickle
from typing import Dict, Literal

import torch
from torch import Tensor
from tqdm import tqdm

from deepaudio.datasets.common_voice import CommonVoice
from deepaudio.environ import COMMON_VOICE_DATASET_DIR

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry


Profile = Dict[str, int]


@ProcessorRegistry.register(DatasetName.COMMON_VOICE)
class CommonVoiceProcessor(DatasetProcessor):
    @torch.inference_mode()
    def process(
        self,
        dataset_dir: str = COMMON_VOICE_DATASET_DIR,
        language: Literal["en"] = "en",
        subset: Literal["train", "test", "validated"] = "train",
        *,
        start_index: int = 0,
        interval: int = 10_000,
        device: str = "cuda",
    ):
        dataset = CommonVoice(
            dataset_dir=dataset_dir,
            language=language,
            subset=subset,
        )

        with self.base.create_env(readonly=False) as env:
            profile: Profile = {}
            open_txn: bool = False
            for i, track in tqdm(enumerate(dataset[start_index:]), total=len(dataset) - start_index):
                if i % interval == 0:
                    txn = env.begin(write=True)
                    open_txn = True

                waveform, sr, txt, filename = track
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

                if i % interval == interval - 1:
                    txn.commit()
                    open_txn = False
                    self.base.update_profile(profile)

            if open_txn:
                txn.commit()
                self.base.update_profile(profile)
# EOF