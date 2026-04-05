# MusicCaps Dataset

MusicCaps music-text dataset loaded using HuggingFace `datasets` library.

## Features

- ✅ Auto-download and cache using `load_dataset`
- ✅ HuggingFace mirror support
- ✅ Random sampling support
- ✅ Streaming mode (saves disk space)
- ✅ Automatic audio processing (resampling)

## Important Note

**Important**: MusicCaps samples are complete 10-second audio clips, and text descriptions match the full audio. **Slicing is not supported**.

If you need different audio durations, consider:
- Using the full 10-second audio
- Or using other datasets that support slicing

## Usage

### Basic Usage

```python
from deepaudio.datasets.music_caps import MusicCaps

# Create dataset (auto-download)
dataset = MusicCaps(
    root_dir='data',
    sample_rate=16000,
    num_channels=1
)

# Random sampling
sample = dataset[0]
print(sample['waveform'].shape)  # torch.Size([1, 160000]) full 10 seconds
print(sample['caption'])  # Text description
```

### As PyTorch DataLoader

```python
from torch.utils.data import DataLoader

dataloader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4
)

for batch in dataloader:
    waveforms = batch['waveform']  # (B, 1, samples)
    captions = batch['caption']    # list of str

    # Train your model
    ...
```

### Streaming Mode (Saves Disk Space)

```python
# Use streaming mode, not saved to disk
dataset = MusicCaps(
    root_dir='data',
    streaming=True  # Streaming download
)

# Still works normally
sample = dataset[0]
```

## Environment Configuration

### Set HuggingFace Mirror (Recommended)

**Mac/Linux**:
```bash
# Add to ~/.zshrc or ~/.bashrc
export HF_ENDPOINT=https://hf-mirror.com

# Reload
source ~/.zshrc
```

**Windows**:
```powershell
# Add to system environment variables
HF_ENDPOINT=https://hf-mirror.com
```

**Or in code** (auto-set):
```python
# Code will auto-set mirror
import os
if 'HF_ENDPOINT' not in os.environ:
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
```

## Data Format

Each sample contains:

```python
Bundle(
    waveform=torch.Tensor,      # (1, samples) audio tensor
    metadata={
        'caption': str,           # Text description
        'aspect_list': list,      # Tag list
        'duration': float,        # Duration (seconds)
        'sample_rate': int,       # Sample rate
    },
    schema=SampleSchema.MIXTURE
)
```

## Parameter Description

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `root_dir` | str/Path | 'data' | Root directory (for caching) |
| `split` | str | 'train' | Dataset split ('train', 'validation') |
| `sample_rate` | int | 16000 | Sample rate |
| `num_channels` | int | 1 | Number of channels |
| `streaming` | bool | False | Whether to use streaming download |

## Dependencies Installation

```bash
# Basic dependencies
pip install torch torchaudio

# HuggingFace datasets
pip install datasets

# Audio processing
pip install soundfile

# Optional: accelerate download
pip install hf_transfer
```

## Dataset Information

- **Paper**: [MusicCaps: Generating Music Captions from Music Audio](https://arxiv.org/abs/2301.11325)
- **Samples**: 5,521 music clips
- **Duration**: 10 seconds each
- **Annotations**: English text descriptions + tag list
- **Source**: AudioSet dataset

## Examples

```python
# Export sample
dataset.export_sample(0)

# Batch export
for i in range(10):
    dataset.export_sample(i)
```

## Troubleshooting

### Download Failed

```bash
# 1. Check network
ping huggingface.co

# 2. Use mirror
export HF_ENDPOINT=https://hf-mirror.com

# 3. Test connection
python -c "
from datasets import load_dataset
ds = load_dataset('google/MusicCaps', split='train')
print(f'Success! {len(ds)} samples')
"
```

### Out of Memory

```python
# Use streaming mode
dataset = MusicCaps(streaming=True)

# Or reduce DataLoader num_workers
dataloader = DataLoader(dataset, num_workers=0)
```

### Audio Loading Failed

```python
# Check if audio file is normal
from datasets import load_dataset
ds = load_dataset('google/MusicCaps', split='train')
item = ds[0]
print(item['audio'])  # View audio info
```
