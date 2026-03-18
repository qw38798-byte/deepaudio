# augment

`augment` provides a waveform augmentation pipeline with:

- quick preset-based construction
- fine-grained per-op control via `AugmentSpec`
- two scheduling modes: `exclusive` and `independent`
- registry-based extension for custom augmentation ops

## Quick Start

```python
from deepaudio import load
from deepaudio.augment import AudioAugment, PRESET

waveform, sr = load("input.wav")  # waveform: (channels, time)

augment = AudioAugment.from_preset(
    sample_rate=sr,
    name=PRESET.CODEC,
    mode="exclusive",  # or "independent"
)

out = augment(waveform)
```

## Build From Custom Specs

```python
from deepaudio.augment import AudioAugment, AugmentSpec, AUGMENT

specs = [
    AugmentSpec(type=AUGMENT.NOISE, kwargs={"snr": (5.0, 15.0)}, p=0.4),
    AugmentSpec(type=AUGMENT.REVERB, kwargs={"delay": (0.01, 0.05), "decay": (0.1, 0.5)}, p=0.3),
    AugmentSpec(type=AUGMENT.GAIN, kwargs={"gain": (0.7, 1.4), "gain_type": "amplitude"}, p=0.3),
]

augment = AudioAugment.from_specs(
    sample_rate=44100,
    specs=specs,
    mode="exclusive",
)
```

`specs` can also be plain dictionaries (normalized by `normalize_augment_specs`):

```python
specs = [
    {"type": "noise", "kwargs": {"snr": (5.0, 15.0)}, "p": 0.5, "enabled": True},
    {"type": "mp3", "kwargs": {}, "p": 0.5},
]
```

## Config-Driven Usage (Hydra/OmegaConf style)

### 1) Preset-based config

```yaml
augment:
  _target_: deepaudio.augment.AudioAugment.from_preset
  sample_rate: ${..sample_rate}
  name: codec
  mode: exclusive
```

Notes:

- Use `name` (`codec`, `mss`, `msr`) to match `from_preset(...)`.
- `mode` is optional and defaults to `exclusive`.

### 2) Custom spec list config

```yaml
augment:
  _target_: deepaudio.augment.AudioAugment.from_specs
  sample_rate: ${..sample_rate}
  mode: independent
  specs:
    - type: noise
      kwargs:
        snr: [5.0, 15.0]
      p: 0.4
    - type: reverb
      kwargs:
        delay: [0.01, 0.05]
        decay: [0.1, 0.5]
      p: 0.3
    - type: mp3
      p: 0.3
```

### 3) Instantiating from config

```python
from hydra.utils import instantiate

augment = instantiate(cfg.dataset.augment)
waveform = augment(waveform)
```

## Mode Semantics

`AudioAugment(mode=...)` supports:

- `exclusive`: sample exactly one augmentation per forward pass (weighted by per-op `p`)
- `independent`: each op is applied independently with Bernoulli(`p`)

Typical choices:

- choose one degradation type -> `exclusive`
- stack multiple perturbations -> `independent`

## Built-in Presets

`PRESET` currently includes:

- `PRESET.CODEC`
- `PRESET.MSS`
- `PRESET.MSR`

Create with `AudioAugment.from_preset(sample_rate, name, mode)`.

## Built-in Augment Ops

`AUGMENT` currently includes:

- `SWAP_CHANNELS`
- `NOISE`
- `GAIN`
- `REVERB`
- `PITCH_SHIFT`
- `TIME_MASKING`
- `MP3`

Common `kwargs`:

- `SWAP_CHANNELS`: no kwargs, swap channel order on axis `-2`
- `NOISE`: `snr` (`float` or `(min, max)`)
- `GAIN`: `gain`, `gain_type` (`amplitude` | `power` | `db`)
- `REVERB`: `delay`, `decay` (seconds and decay range)
- `PITCH_SHIFT`: forwarded to `torchaudio.transforms.PitchShift` (for example, `pitch_shift_steps`)
- `TIME_MASKING`: forwarded to `torchaudio.transforms.TimeMasking` (for example, `time_mask_param`)
- `MP3`: requires `sample_rate`; uses `torchcodec` first, falls back to `torchaudio.io.AudioEffector`

## Export Augmented Examples

```python
augment.test(
    waveform,
    sample_rate=sr,
    save_dir="assets/augment_examples",
)
```

This exports one `.wav` per registered augment op.

## Extend With Custom Ops

```python
from torch import nn
from deepaudio.augment.core import AugmentRegistry


@AugmentRegistry.register("my_aug")
class MyAug(nn.Module):
    def __init__(self, strength: float = 0.1):
        super().__init__()
        self.strength = strength

    def forward(self, x):
        return x * (1.0 - self.strength)
```

Then use it in specs with `AugmentSpec(type="my_aug", kwargs={"strength": 0.2})`.

## I/O Convention

- expected input shape: `(..., channels, time)`
- output shape is preserved
- most ops are stochastic; set random seeds for reproducibility
