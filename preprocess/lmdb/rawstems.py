import lmdb
import pickle
import warnings
from typing import List, Dict

import torch
from torch import Tensor
from tqdm import tqdm
from torchaudio.functional import resample

from deepaudio.datasets import RawStemsTrain
from deepaudio.environ import DEFAULT_DATASET_DIR

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry


@ProcessorRegistry.register(DatasetName.RAWSTEMS)
class RawStemsProcessor(DatasetProcessor):
    @torch.inference_mode()
    def process(
        self,
        dataset_dir: str = DEFAULT_DATASET_DIR,
        *,
        start_index: int = 0,
        device: str = "cuda",
    ):
        dataset = RawStemsTrain(dataset_dir=dataset_dir)
        for track_dict, sr, name in tqdm(dataset[start_index:]):
            self._process_single(track_dict, sr, name, device=device)

    def fix_single(self, name: str, device: str = "cuda"):
        dataset = RawStemsTrain(dataset_dir=self.base.dataset_dir)
        name_list = [f.name for f in dataset.file_list]
        index = name_list.index(name)
        self._process_single(*dataset[index], force=True, device=device)

    @torch.inference_mode()
    def _process_single(
        self,
        track_dict: Dict[str, List[Tensor]],
        sr: int,
        name: str,
        *,
        force: bool = False,
        device: str = "cuda",
    ):
        if not force:
            if name in self.base.profiles[DatasetName.RAWSTEMS]:
                print(f"Skip {name}: {self.base.profiles[DatasetName.RAWSTEMS][name]}")
                return
            elif sr is None:
                print(f"Skip {name}: no available audios")

        profiles = {}

        with lmdb.Environment(
            str(self.base.save_dir).encode(),
            map_size=int(self.base.map_size)
        ) as environ:
            txn = environ.begin(write=True)

            for label, waveform_list in track_dict.items():
                segment_list = []

                for waveform in waveform_list:
                    waveform: Tensor = waveform.to(device)

                    if waveform.size(-1) < self.sad.window_size:
                        continue

                    if sr != self.sample_rate:
                        warnings.warn(f"{name}: Resampling from {sr} to {self.sample_rate}")
                        waveform = resample(waveform, sr, self.sample_rate)

                    waveform, _ = self.sad(waveform)
                    segment_list += waveform.unbind(dim=1)

                for n, seg in enumerate(segment_list):
                    value = pickle.dumps(seg.cpu())
                    txn.put(f"{name}_{label}_{n}".encode(), value)

                profiles[label] = len(segment_list)

            txn.commit()
        self.base.update_profile({DatasetName.RAWSTEMS: {name: profiles}})
