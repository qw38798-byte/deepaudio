import bisect
import itertools
from pathlib import Path
from typing import Dict, List, Optional

import torchaudio
from torch.utils.data import Dataset

from deepaudio.environ import VCTK_DATASET_DIR

from ..utils import SegmentMixin
from ..utils.registry import DatasetRegistry, DatasetName


def collate_speeches(dir: Path):
    return sorted([path.stem.split("_")[-1] for path in dir.iterdir()])


@DatasetRegistry.register(DatasetName.VCTK)
class VCTK(SegmentMixin, Dataset):
    """
    This CSTR VCTK Corpus includes around 44-hours of speech data uttered by 110 English speakers with various accents.
    Each speaker reads out about 400 sentences, which were selected from a newspaper,
    the rainbow passage and an elicitation paragraph used for the speech accent archive.

    **Usage**
    >>> dataset = VCTK()
    >>> dataset[0]
    (tensor([[-0.0024, -0.0035, -0.0033,  ..., -0.0300, -0.0290, -0.0313]]),
    48000,
    'Please call Stella.',
    'p225_001_mic2.flac')
    """
    def __init__(
        self,
        dataset_dir: Path = VCTK_DATASET_DIR,
        mic_id: int = 1,
        return_txt: bool = False,
        num_channels: int = 1,
        duration: Optional[float] = None,
        sample_rate: int = 48000
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "vctk"

        self.flac_dir = self.dataset_dir / "wav48_silence_trimmed"
        self.txt_dir = self.dataset_dir / "txt"
        self.return_txt = return_txt

        speakers = []
        for path in self.flac_dir.iterdir():
            if path.is_dir():
                speaker = path.name
                if not return_txt or (self.txt_dir / speaker).exists():
                    speakers.append(path.name)
        self.speakers: List[str] = sorted(speakers)

        # E.g. p233_244_mic1.flac
        self.mic = "mic1" if mic_id else "mic2"

        self.speeches: Dict[str, List[int]] = {}

        if return_txt:
            self.speeches = {
                speaker: collate_speeches(self.txt_dir / speaker)
            for speaker in self.speakers
            }
        else:
            for speaker in self.speakers:
                self.speeches[speaker] = []
                speech_dir: Path = self.flac_dir / speaker
                for path in speech_dir.iterdir():
                    if path.stem.endswith(self.mic):
                        self.speeches[speaker].append(path.stem.split("_")[1])

        self.counts = [ len(self.speeches[speaker]) for speaker in self.speakers ]
        self.prefix_counts = list(itertools.accumulate(self.counts))

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

    def __len__(self):
        return sum(self.counts)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))
        speaker_index = bisect.bisect_right(self.prefix_counts, index)

        speech_index = index
        if speaker_index > 0:
            speech_index = index - self.prefix_counts[speaker_index - 1]

        speaker = self.speakers[speaker_index]
        speech = self.speeches[speaker][speech_index]

        # E.g. p233_181_mic1.flac
        flac_name = f"{speaker}_{speech}_{self.mic}.flac"
        flac_path = self.flac_dir / speaker / flac_name
        wav = self.load_segment(flac_path)

        content = None
        if self.return_txt:
            # E.g. p233_076.txt
            txt_name = f"{speaker}_{speech}.txt"
            txt_path = self.txt_dir / speaker / txt_name
            with open(txt_path, 'r', encoding='utf-8') as file:
                content = file.read().strip()

        return wav, content, flac_path.name

    def export(self, save_dir: Path = None):
        if save_dir is None:
            save_dir = "vctk_assets"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for index in [0, 231, 587]:
            wav, sr, flac_path = self[index]

            torchaudio.save(
                f"{save_dir}/{Path(flac_path).stem}.wav",
                wav, sample_rate=sr
            )
# EOF