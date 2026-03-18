import pickle
from pathlib import Path
from typing import Dict, Any
from dataclasses import asdict, dataclass

import yaml
import lmdb
from torch import Tensor, nn as nn

from deepaudio.utils.sad import SourceActivityDetector
from deepaudio.environ import DEFAULT_WORKSPACE


@dataclass
class Config:
    # Static
    save_dir: str = DEFAULT_WORKSPACE + "/lmdb"
    map_size: int = 1e13
    # Segment
    sample_rate: int = 44100
    duration: float = 2.
    overlap_ratio: float = 0.5
    # SourceActivityDetector
    n_chunks_per_segment: int = 10


class _Base:
    config: Config
    # Mutable
    source_activity_detector: SourceActivityDetector
    profile: Dict[Any, Any]

    def __init__(self, config: Config = None):
        if config is None:
            config = Config()
        self.config = config
        # Create save_dir
        self.save_dir = Path(self.config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        # Check config
        if (self.save_dir / "config.yaml").exists():
            with open(self.save_dir / "config.yaml", "r") as f:
                config_dict: Dict[str, Any] = yaml.safe_load(f)

            for key, value in config_dict.items():
                if config_dict[key] != getattr(self.config, key):
                    print(f"Mismatched {key}: Old={value} vs. New={getattr(self.config, key)} ")

        with open(self.save_dir / "config.yaml", "w") as f:
            yaml.dump(asdict(self.config), f, indent=4)

        # Create SAD
        self.sad = SourceActivityDetector(
            sample_rate=self.config.sample_rate,
            duration=self.config.duration,
            overlap_ratio=self.config.overlap_ratio,
            n_chunks_per_segment=self.config.n_chunks_per_segment
        )
        # Profile
        if (self.save_dir / "profile.yaml").exists():
            with open(self.save_dir / "profile.yaml", "r") as f:
                self.profile = yaml.safe_load(f)
        else:
            self.profile = {}

    def update_profile(self, profile: Dict[Any, Any]):
        self.profile |= profile
        with open(self.save_dir / f"profile.yaml", "w") as f:
            yaml.dump(self.profile, f, indent=4)


class Base(_Base):
    """ Base of LMDB Processor

    Files under `save_dir`:

    - `data.mdb`: maintains key-value pairs.

    - `config.yaml`: Configuration file containing processing parameters:
        - sample_rate (int): e.g., 44100
        - duration (float): Duration of each segment in seconds.
        - overlap_ratio (float): Overlap ratio between consecutive segments.
        - n_chunks_per_segment (int): Number of chunks per segment for the SourceActivityDetector.

    - `profile.yaml`: Metadata file:
    """
    def create_env(
        self,
        readonly: bool=False,
        max_dbs: int=0
    ):
        return lmdb.Environment(
            str(self.config.save_dir).encode(),
            map_size=int(self.config.map_size),
            readonly=readonly,
            max_dbs=max_dbs,
        )

    @classmethod
    def from_kwargs(
        cls,
        save_dir: Path = f"{DEFAULT_WORKSPACE}/lmdb",
        sample_rate: int = 44100,
        duration: float = 2.,
        overlap_ratio: float = 0.5,
    ):
        return cls(config=Config(
            save_dir=save_dir,
            sample_rate=sample_rate,
            duration=duration,
            overlap_ratio=overlap_ratio,
        ))

    def open(self):
        self.env = lmdb.Environment(
            str(self.save_dir).encode(),
            readonly=True,
            lock=False,
        )
        self.txn = self.env.begin()

    def get(self, key: str) -> Tensor:
        value = self.txn.get(key.encode())
        return pickle.loads(value)
# EOF