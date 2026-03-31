from ._core import get_env_path
from .dataset import DEFAULT_PRETRAINED


DAC_PATH = get_env_path(
    ["DEEPAUDIO_DAC_PATH", "DAC_PATH"],
    f"{DEFAULT_PRETRAINED}/dac/weights_44khz_8kbps_0.0.1.pth",
)


SSAST_PATH = get_env_path(
    ["DEEPAUDIO_SSAST_PATH", "SSAST_PATH"],
    f"{DEFAULT_PRETRAINED}/ssast/SSAST-Base-Patch-400.pth",
)


HTDEMUCS_PATH = get_env_path(
    ["DEEPAUDIO_HTDEMUCS_PATH", "HTDEMUCS_PATH"],
    f"{DEFAULT_PRETRAINED}/htdemucs/htdemucs_6s.onnx",
)