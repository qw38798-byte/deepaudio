import pickle

import torch
from torch import Tensor
from torchaudio.functional import resample
from tqdm import tqdm

from deepaudio import environ
from deepaudio.datasets.daps import DAPS
from torchaudio.datasets.musdb_hq import MUSDB_HQ
from deepaudio.datasets.audioset import AudioSet

from .types import DatasetName
from .registry import DatasetProcessor, ProcessorRegistry


@ProcessorRegistry.register(DatasetName.DAC)
class DACProcessor(DatasetProcessor):
    """
    For evaluation, we use the evaluation segments from AudioSet [14],
    two speakers that are held out from DAPS [26] (F10, M10) for speech,
    and the test split of MUSDB [31].
    We extract 3000 10-second segments (1000 from each domain), as our test set.
    """
    def check(self):
        assert self.duration == 10.

    def split(self, waveform: Tensor, sr: int):
        # Resample
        waveform = resample(waveform, sr, self.sample_rate).clamp(-1., 1.)
        segments = self.sad(waveform)[0].unbind(dim=1) # [(num_channels, win_length)]
        return segments

    def process(self):
        self.check()
        self.process_speech()
        self.process_music()
        self.process_env()

    @torch.inference_mode()
    def process_speech(
        self,
        *,
        device: str = "cuda",
    ):
        dataset = DAPS(dataset_dir=environ.DAPS_DATASET_DIR)

        with self.base.create_env(readonly=False, max_dbs=3) as env:
            db = env.open_db(b"speech")
            txn = env.begin(db=db, write=True)

            cur = 0
            with tqdm(dataset) as pbar:
                for track in pbar:
                    waveform, sr, subset, filename = track
                    pbar.set_description("SPEECH")
                    filename: str

                    if filename.startswith("f10") or filename.startswith("m10"):
                        waveform: Tensor = waveform.to(device)
                        segments = self.split(waveform, sr)

                        for n, seg in enumerate(segments):
                            value = pickle.dumps(seg.cpu())
                            index = cur + n
                            pbar.set_postfix(index=index)
                            txn.put(f"{index}".encode(), value)

                        cur += len(segments)

                    if cur > 1000:
                        break

                txn.commit()

    @torch.inference_mode()
    def process_music(
        self,
        *,
        device: str = "cuda",
    ):
        dataset = MUSDB_HQ(
            root=environ.MUSDBHQ_DATASET_DIR,
            subset="test",
            sources=["mixture"],
        )

        with self.base.create_env(readonly=False, max_dbs=3) as env:
            db = env.open_db(b"music")
            txn = env.begin(db=db, write=True)

            cur = 0
            with tqdm(dataset) as pbar:
                for track in pbar:
                    pbar.set_description("MUSIC")

                    waveform, sr, num_frames, filename = track

                    waveform: Tensor = waveform[0].to(device)
                    segments = self.split(waveform, sr)

                    for n, seg in enumerate(segments):
                        value = pickle.dumps(seg.cpu())
                        index = cur + n
                        pbar.set_postfix(index=index)
                        txn.put(f"{index}".encode(), value)

                    cur += len(segments)

                    if cur > 1000:
                        break
                txn.commit()

    @torch.inference_mode()
    def process_env(
        self,
        *,
        device: str = "cuda",
    ):
        dataset = AudioSet(
            dataset_dir=environ.AUDIOSET_DATASET_DIR,
            subset="validation",
        )

        with self.base.create_env(readonly=False, max_dbs=3) as env:
            db = env.open_db(b"env")
            txn = env.begin(db=db, write=True)

            cur = 0
            with tqdm(dataset) as pbar:
                pbar.set_description("ENV")
                for track in pbar:
                    waveform, sr, label_names, filename = track

                    waveform: Tensor = waveform[0].to(device)
                    segments = self.split(waveform, sr)

                    for n, seg in enumerate(segments):
                        value = pickle.dumps(seg.cpu())
                        index = cur + n
                        pbar.set_postfix(index=index)
                        txn.put(f"{index}".encode(), value)

                    cur += len(segments)

                    if cur > 1000:
                        break

                txn.commit()
# EOF