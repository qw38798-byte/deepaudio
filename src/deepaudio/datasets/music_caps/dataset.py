"""
MusicCaps Dataset

Load MusicCaps dataset using HuggingFace datasets library

MusicCaps dataset only contains metadata (ytid, start_s, end_s, caption),
audio needs to be downloaded via yt-dlp from YouTube.

Usage:
```python
from deepaudio.datasets.music_caps import MusicCaps

dataset = MusicCaps(root_dir='data', sample_rate=16000, num_channels=1)
sample = dataset[0]
print(sample['waveform'].shape)  # (1, 160000) full 10 seconds
print(sample['caption'])
```
"""

import os
import logging
import random
from pathlib import Path
from typing import Optional

import torch
import torchaudio
from torch.utils.data import Dataset

from deepaudio.environ import MUSIC_CAPS_DIR
from deepaudio.protocol.dataset import AudioDataset, Bundle, MetadataKey, SampleSchema

# Set HuggingFace mirror
if 'HF_ENDPOINT' not in os.environ:
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    logging.info(f"🌐 Set HuggingFace mirror: {os.environ['HF_ENDPOINT']}")

logger = logging.getLogger(__name__)


class MusicCaps(Dataset, AudioDataset):
    """
    The MusicCaps dataset contains 5,521 music examples (10s per example) with English text captions.

    Paper: https://arxiv.org/abs/2301.11325

    Dataset format:
    {
        'ytid': '-0Gj8-vB1q4',
        'start_s': 30,
        'end_s': 40,
        'caption': 'The low quality recording features...',
        'aspect_list': "['low quality', 'sustained strings melody', ...]"
    }

    Note:
    - Audio duration is 10 seconds (end_s - start_s)
    - Text description matches full audio, no slicing supported
    - Audio downloaded via yt-dlp from YouTube and cached
    """
    duration = 10.

    def __init__(
        self,
        root_dir: str | Path = MUSIC_CAPS_DIR,
        split: str = 'train',
        sample_rate: int = 44100,
        num_channels: int = 2,
        streaming: bool = False
    ):
        """
        Args:
            root_dir: Root directory (for caching)
            split: Dataset split ('train', 'validation')
            sample_rate: Sample rate
            num_channels: Number of channels
            streaming: Use streaming download
        """
        super().__init__()

        self.root_dir = Path(root_dir)
        self.split = split
        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.streaming = streaming
        self.schema = SampleSchema.MIXTURE

        # MusicCaps cache directory
        self.musiccaps_dir = self.root_dir / 'music_caps'
        print(f"MusicCaps directory: {self.musiccaps_dir}")
        self.musiccaps_dir.mkdir(parents=True, exist_ok=True)

        # Audio cache directory
        self.audio_cache_dir = self.musiccaps_dir / 'audio_cache'
        self.audio_cache_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        self._load_dataset()

    def _load_dataset(self):
        """Load metadata using HuggingFace datasets"""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "Please install datasets library: pip install datasets"
            )

        logger.info(f"📥 Loading MusicCaps from HuggingFace ({self.split} split)...")

        try:
            # Load dataset
            self.hf_dataset = load_dataset(
                # 'google/MusicCaps',
                "CLAPv2/MusicCaps",
                split=self.split,
                cache_dir=self.musiccaps_dir / 'cache',
                streaming=self.streaming
            )

            logger.info(f"✅ Dataset loaded successfully: {len(self.hf_dataset)} samples")

        except Exception as e:
            logger.error(f"❌ Failed to load: {e}")
            logger.info("Hint: If network issues, set HuggingFace mirror:")
            logger.info("export HF_ENDPOINT=https://hf-mirror.com")
            raise

    def _load_audio(self, item: dict) -> torch.Tensor:
        """
        Load audio from YouTube

        Args:
            item: Dataset item containing ytid, start_s, end_s

        Returns:
            (num_channels, samples) audio tensor
        """
        # try:
        audio_data = item['audio']
        samples = audio_data.get_all_samples()
        waveform = self._match_waveform(samples.data, audio_data.metadata.sample_rate)
        return waveform

        # except Exception as e:
        #     logger.error(f"❌ Audio loading failed: {e}")
        #     # Return silence
        #     return torch.zeros(self.num_channels, 10 * self.sample_rate)

    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.hf_dataset)

    def __getitem__(self, index: int) -> Bundle:
        """
        Get sample

        Returns:
            Bundle with:
                - waveform: (num_channels, samples) audio tensor
                - metadata: metadata dict
        """
        # Get sample from HuggingFace dataset
        item = self.hf_dataset[index]

        # Load audio
        waveform = self._load_audio(item)

        # Extract metadata
        caption = item.get('caption', '')
        aspect_list_str = item.get('aspect_list', '[]')

        # Parse aspect_list (could be string or list)
        if isinstance(aspect_list_str, str):
            import ast
            try:
                aspect_list = ast.literal_eval(aspect_list_str)
            except:
                aspect_list = []
        else:
            aspect_list = aspect_list_str if isinstance(aspect_list_str, list) else []

        # Build Bundle
        metadata = {
            MetadataKey.CAPTION: caption,
            MetadataKey.SAMPLE_RATE: self.sample_rate,
            MetadataKey.ASPECT_LIST: aspect_list,
            MetadataKey.YTID: item.get('ytid', ''),
        }

        return Bundle(
            waveform=waveform,
            metadata=metadata,
            schema=self.schema
        )

    def get_random_sample(self) -> torch.Tensor:
        """Get random sample (full audio)"""
        index = random.randint(0, len(self) - 1)
        bundle = self[index]
        return bundle.waveform

    def export_sample(self, index: int, save_dir: Optional[Path] = None):
        """Export sample to file"""
        if save_dir is None:
            save_dir = 'outputs/exported_samples'

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Get sample
        bundle = self[index]

        # Save audio
        audio_file = save_dir / f'sample_{index}.wav'
        torchaudio.save(
            str(audio_file),
            bundle.waveform,
            self.sample_rate
        )

        # Save caption
        caption_file = save_dir / f'sample_{index}.txt'
        with open(caption_file, 'w', encoding='utf-8') as f:
            f.write(bundle.metadata[MetadataKey.CAPTION])

        logger.info(f"✅ Sample exported to: {audio_file}")

        return audio_file, caption_file
