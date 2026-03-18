from dataclasses import dataclass
from typing import Optional


@dataclass
class HyperConnectionConfig:
    expansion_rate: Optional[int] = None
    dynamic: bool = False
    manifold_constrained: bool = False


@dataclass
class AttentionConfig:
    num_heads: int = 32
    num_kv_heads: Optional[int] = None
    backend: str = "auto"
