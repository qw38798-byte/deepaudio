from .core import get_env_path
from .dataset import DEFAULT_PRETRAINED


DAC_DIR = get_env_path(
    ["DAC_DIR"],
    f"{DEFAULT_PRETRAINED}/dac",
)


SSAST_PATH = get_env_path(
    ["DEEPAUDIO_SSAST_PATH", "SSAST_PATH"],
    f"{DEFAULT_PRETRAINED}/ssast/SSAST-Base-Patch-400.pth",
)


HTDEMUCS_PATH = get_env_path(
    ["DEEPAUDIO_HTDEMUCS_PATH", "HTDEMUCS_PATH"],
    f"{DEFAULT_PRETRAINED}/htdemucs/htdemucs_6s.onnx",
)


DYNACODEC_DIR = get_env_path(
    ["DEEPAUDIO_DYNACODEC_DIR", "DYNACODEC_DIR"],
    f"{DEFAULT_PRETRAINED}/dynacodec",
)