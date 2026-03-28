import torchaudio
import pandas as pd
import h5py
import librosa
import numpy as np
from torchaudio.datasets import MUSDB_HQ

from typing import Tuple
from pathlib import Path
from dataclasses import dataclass
from deepaudio.utils.sad import SourceActivityDetector
from deepaudio.utils.types import KEY, DatasetName, LabelName
from tqdm import tqdm

META_DIRNAME = "meta"


@dataclass(eq=False)
class Preprocessor:
    root: str = "dataset",
    workspace: str = "workspace"
    sample_rate: int = 44100
    duration: float = 3.
    overlap_ratio: float = 0.25
    sources: Tuple[LabelName] = (LabelName.BASS, LabelName.DRUMS, LabelName.OTHER, LabelName.VOCALS)
    enable_hdf5: bool = True
    def __post_init__(self):
        self.workspace = Path(self.workspace)

    def process(self, dataset: DatasetName):
        if dataset == DatasetName.MUSDB_HQ:
            self.process_musdb()
        else:
            raise NotImplementedError(f"{dataset}")

    def process_musdb(self):
        sad = SourceActivityDetector(
            sample_rate=44100,
            duration=self.duration,
            overlap_ratio=self.overlap_ratio,
        )

        save_dir: Path = self.workspace / META_DIRNAME

        if self.enable_hdf5:
            hdf5s_dir = save_dir / "hdf5s" / DatasetName.MUSDB_HQ

        for subset in ["train", "test"]:
            sources = (LabelName.BASS, LabelName.DRUMS, LabelName.OTHER, LabelName.VOCALS)
            dataset = MUSDB_HQ(
                root=self.root,
                subset=subset,
                sources=sources,
            )

            meta_dict = { key: [] for key in (KEY.URI, KEY.OFFSET, KEY.LabelName) }

            for track in tqdm(dataset):
                audio, sr, num_frames, name = track

                _ext = ".h5" if self.enable_hdf5 else ".wav"

                file_path = f"{name}.{_ext}"

                if sr != self.sample_rate:
                    res_type: str="kaiser_fast"

                    audio = librosa.resample(
                        audio,
                        sr,
                        self.sample_rate,
                        res_type=res_type,
                    )

                if self.enable_hdf5:
                    uri = hdf5s_dir / file_path
                    with h5py.File(uri, "w") as hf:
                        hf.attrs[KEY.SAMPLE_RATE] = self.sample_rate
                        hf.attrs[KEY.NAME] = name
                        hf.attrs[KEY.NUM_FRAMES] = num_frames

                        for i, source in enumerate(sources):
                            hf.create_dataset(
                                source,
                                data=audio[i],
                                dtype=np.float32
                            )

                else:
                    uri = self.root / DatasetName.MUSDB_HQ / subset / file_path

                for i, source in enumerate(sources):
                    indices = sad.calculate_salient_indices(audio[i])
                    meta_dict[KEY.OFFSET] += indices
                    meta_dict[KEY.URI] += [uri] * len(indices)
                    meta_dict[KEY.LabelName] += [source] * len(indices)

            df = pd.DataFrame(meta_dict)
            indices_dir = save_dir / "indices" /DatasetName.MUSDB_HQ
            indices_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(indices_dir / f"{subset}.csv")
# EOF
