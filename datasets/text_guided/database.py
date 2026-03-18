import random
from typing import Dict, List
from pathlib import Path

import torch
import torchaudio

from ..musdb_hq import MUSDB_HQ as _MUSDB_HQ
from ..rawstems import RawStemsTrain
from ..protocol import NamedDataset
from .types import PRIMARY, SUBCATEGORY, SOURCE, DATASET, TO_PRIMARY


class MUSDB_HQ(_MUSDB_HQ):
    def random_choice(self, source: PRIMARY):
        match source:
            case PRIMARY.BASS:
                source = "bass"
            case PRIMARY.VOCALS:
                source = "vocals"
            case PRIMARY.RHYTHM:
                source = "drums"
            case _:
                raise ValueError(f"Unknown source: {source} for MUSDB_HQ")
        return super().random_choice(source)


class DataBase:
    def __init__(
        self,
        num_channels: int = 2,
        duration: float = 4.,
        sample_rate: int = 44100,
        sources: List[SOURCE] = None,
        required_sources: List[SOURCE] = None,
        max_num_sources: int = None,
        max_num_tracks_per_source: int = 2,
    ):
        segment_kwargs = dict(
            num_channels=num_channels,
            duration=duration,
            sample_rate=sample_rate
        )
        self.datasets: Dict[DATASET, NamedDataset] = {
            DATASET.MUSDB_HQ: MUSDB_HQ(**segment_kwargs),
            DATASET.RAWSTEMS: RawStemsTrain(**segment_kwargs)
        }

        if sources is None:
            sources = sorted(set(PRIMARY) | set(SUBCATEGORY))
        self.sources = sources
        if required_sources is None:
            required_sources = []
        self.required_sources = required_sources

        self.source_to_datasets: Dict[SOURCE, List[NamedDataset]] = {
            source: [] for source in self.sources
        }

        for source in self.sources:
            if source in [PRIMARY.VOCALS, PRIMARY.RHYTHM, PRIMARY.BASS]:
                self.source_to_datasets[source].append(self.datasets[DATASET.MUSDB_HQ])
            self.source_to_datasets[source].append(self.datasets[DATASET.RAWSTEMS])

        if max_num_sources is None:
            max_num_sources = min(len(self.sources), 4)

        self.max_num_sources = max_num_sources
        self.max_num_tracks = max_num_tracks_per_source

        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration
        self.expected_len = int(self.sample_rate * self.duration)

    def __getitem__(self, _):
        sources = self._generate_sources()
        waveform_dict = { source: [] for source in sources }
        for source in sources:
            waveforms = self._generate_tracks(source)
            waveform_dict[source] += waveforms
        return waveform_dict

    def _generate_sources(self, ):
        for source in self.required_sources:
            if source not in self.sources:
                raise ValueError(f"required source {source} is not in sources")

        min_sources = min(len(self.sources), 2)
        if self.max_num_sources > 1:
            num_sources = random.choice(range(min_sources, self.max_num_sources + 1))
        else:
            num_sources = min_sources

        if len(self.required_sources) > num_sources:
            num_sources = len(self.required_sources)

        remaining = [s for s in self.sources if s not in self.required_sources]
        extra = random.sample(remaining, k=max(0, num_sources - len(self.required_sources)))
        return list(self.required_sources) + extra

    def _generate_tracks(self, source: SOURCE):
        if self.max_num_tracks > 1:
            num_tracks = random.choice(range(1, self.max_num_tracks + 1))
        else:
            num_tracks = 1
        waveforms = []
        for _ in range(num_tracks):
            waveform = self._random_choice(source)

            cur_len = waveform.size(-1)
            if cur_len < self.expected_len:
                pad = self.expected_len - cur_len
                waveform = torch.nn.functional.pad(waveform, (0, pad))
            waveforms.append(waveform)
        return waveforms

    def _random_choice(self, source: SOURCE):
        datset = random.choice(self.source_to_datasets[source])
        return datset.random_choice(source)

    def export(self, save_dir: Path = None):
        if save_dir is None:
            save_dir = "assets"
        save_dir = Path(save_dir) / self.__class__.__name__
        save_dir.mkdir(parents=True, exist_ok=True)

        waveform_dict = self[0]

        for source, waveforms in waveform_dict.items():
            for i, waveform in enumerate(waveforms):
                cur_dir = save_dir

                if source in SUBCATEGORY:
                    cur_dir = cur_dir / TO_PRIMARY[source]
                    cur_dir.mkdir(parents=True, exist_ok=True)

                torchaudio.save(
                    f"{cur_dir}/{source}_{i}.wav",
                    waveform, sample_rate=self.sample_rate
                )
# EOF
