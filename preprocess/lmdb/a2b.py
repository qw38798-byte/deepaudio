import lmdb
import pickle
from typing import Literal
# import sys

import torch
from torch.nn.functional import pad
from tqdm import tqdm

from deepaudio.environ import A2B_DATASET_DIR
from deepaudio.datasets.btpab import BTPAB
from deepaudio.datasets.urban import URBAN
from deepaudio.datasets.a2b import A2B10R1, A2B10R2, A2B4MP, A2B2MP

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry

DTYPE = Literal["URBAN", "BTPAB", "10-A2B-R1", "10-A2B-R2", "4-A2B-MP", "2-A2B-MP"]


@ProcessorRegistry.register(DatasetName.A2B)
class A2BProcessor(DatasetProcessor):
    @torch.inference_mode()
    def process(
        self,
        dataset_dir: str = A2B_DATASET_DIR,
        dataset_type: DTYPE = "10-A2B-R1",
        subset: str = "train",
        *,
        start_index: int = 0,
    ):
        assert self.base.config.sample_rate == 48000

        match dataset_type:
            case "urban":
                dataset = URBAN(dataset_dir, subset=subset)
            case "btpab":
                dataset = BTPAB(dataset_dir, subset=subset)
            case "10-A2B-R1":
                dataset = A2B10R1(dataset_dir, subset=subset)
            case "10-A2B-R2":
                dataset = A2B10R2(dataset_dir, subset=subset)
            case "4-A2B-MP":
                dataset = A2B4MP(dataset_dir, subset=subset)
            case "2-A2B-MP":
                dataset = A2B2MP(dataset_dir, subset=subset)

        with lmdb.Environment(
            str(self.base.save_dir).encode(),
            map_size=int(self.base.map_size)
        ) as env:
            profiles = {}

            for track in tqdm(dataset[start_index:], total=len(dataset) - start_index):
                txn = env.begin(write=True)

                ambisonic, binaural, name = track
                assert ambisonic.size(-1) == binaural.size(-1)

                segment_length = int(self.base.config.duration * 48000)
                if segment_length > ambisonic.size(-1):
                    ambisonic = pad(ambisonic, (0, segment_length - ambisonic.size(-1)))
                    binaural = pad(binaural, (0, segment_length - binaural.size(-1)))

                overlap_length = int(self.base.config.overlap_ratio * segment_length)

                ambisonic = ambisonic.unfold(
                    dimension=-1,
                    size=segment_length,
                    step=segment_length - overlap_length
                ).permute(1, 0, 2).unbind()

                binaural = binaural.unfold(
                    dimension=-1,
                    size=segment_length,
                    step=segment_length - overlap_length
                ).permute(1, 0, 2).unbind()

                for i, (input, target) in enumerate(zip(ambisonic, binaural)):
                    value = pickle.dumps(input.clone())
                    # print(sys.getsizeof(value) / (2**20))
                    txn.put(f"{subset}_{name}_{i:04d}_ambisonic".encode(), value)

                    value = pickle.dumps(target.clone())
                    txn.put(f"{subset}_{name}_{i:04d}_binaural".encode(), value)

                profiles[name] = len(ambisonic)

                txn.commit()

                self.base.update_profile({dataset_type: {subset: profiles}})
# EOF