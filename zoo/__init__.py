from .registry import PretrainedModelRegistry, ZooName
import warnings

try:
    from .ssast import SSAST
except ImportError:
    warnings.warn(
        'install timm == 0.4.5 to enable SSAST, the code might not be compatible with newer versions.'
    )