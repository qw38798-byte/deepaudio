"""
Self-attentions are largely based on flash-linear-attention,
we provide cross-attentions with similar interfaces.
"""
from .attn import Attention
from .gated_deltanet import GatedDeltaNet
from .kernel import (
    get_kernel,
    get_default_backend,
    set_default_backend,
    resolve_backend,
    has_flash,
    KernelBackend
)
