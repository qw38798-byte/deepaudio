"""
Dynamic Audio Mixture Dataset for Music Source Separation

A PyTorch Dataset that dynamically creates training samples by mixing audio tracks
from multiple source datasets (e.g., MUSDB-HQ and RawStems). This dataset supports
both conditional and unconditional source separation tasks with configurable
mixing strategies and audio augmentations.
"""
from .dataset import DynamicMixer