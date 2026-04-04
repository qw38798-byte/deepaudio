from dataclasses import dataclass, field, asdict

from deepaudio.module import NormType


@dataclass
class HCConfig:
    expansion_rate: int | None = None # N
    dynamic: bool = False
    norm_type: NormType = NormType.RMS
    # mHC: https://arxiv.org/abs/2512.24880
    manifold_constrained: bool = True


@dataclass
class BlockConfig:
    hidden_size: int
    num_heads: int
    rope_theta: float = 1e4
    dim_feedforward: int | None = None
    dropout: float = 0.0
    hc_config: HCConfig = field(default_factory=HCConfig)

    @property
    def hc_kwargs(self):
        return asdict(self.hc_config) | {"hidden_size": self.hidden_size}
