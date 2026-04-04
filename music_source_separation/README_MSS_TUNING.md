# MSS Tuning Notes

Last updated: 2026-04-04

This document records the current tuning conclusions for CLASP on the music
source separation (MSS) task.

## Scope

Current tuning scope:

- model: `clasp/baseline`
- hidden channels: `[64, 128, 256]`
- kernel size: `63`
- input formats:
  `complex_spectrum`, `magnitude_spectrum`, `magnitude_phase`
- output formats:
  `complex_spectrum`, `complex_mask`, `magnitude_spectrum`,
  `magnitude_mask_phase_residual`
- residual attention: `null`, `eca`, `se`

The first search stage used a short proxy run:

- `max_epochs=1`
- `limit_train_batches=500`
- `limit_val_batches=8`
- `batch_size=1`
- `duration=4.0`

## Verified Setup

Loss wiring has been checked for MSS:

- `task=music_source_separation` uses
  [`MSSLoss.from_preset(...)`](../src/deepaudio/task/music_source_separation/pl_module.py)
- the current preset is `L1_WAV_L1_SP`, defined in
  [`src/deepaudio/loss/task/music_source_separation.py`](../src/deepaudio/loss/task/music_source_separation.py)
- this is not the codec task loss

Important detail about the current MSS loss:

- `MSSLoss(L1_WAV_L1_SP)` combines waveform L1 and STFT L1
- the STFT term is complex STFT L1, not magnitude-only L1
- see
  [`src/deepaudio/loss/task/music_source_separation.py`](../src/deepaudio/loss/task/music_source_separation.py),
  [`src/deepaudio/loss/multiple/spectral.py`](../src/deepaudio/loss/multiple/spectral.py),
  and [`src/deepaudio/loss/single/common.py`](../src/deepaudio/loss/single/common.py)

Logging has also been checked:

- the logger used in tuning runs is `wandb`
- validation metrics are logged at `on_validation_epoch_end`, so `val/*`
  appears after validation finishes instead of every step

## Output Format Semantics

The output-format implementation matters for interpreting early loss values.

- `complex_spectrum`: predicts complex spectrum directly
- `complex_mask`: predicts a complex mask and multiplies it with the reference
  spectrogram
- `magnitude_spectrum`: predicts magnitude only and reconstructs waveform with
  the reference phase
- `magnitude_mask_phase_residual`: predicts magnitude mask, magnitude offset,
  and phase residual

See
[`src/deepaudio/model/utils/spectral.py`](../src/deepaudio/model/utils/spectral.py).

Two practical consequences:

1. `output=magnitude_spectrum` is easier to optimize in short runs because it
   predicts fewer channels.
2. `output=magnitude_spectrum` does not correct phase; it reuses the reference
   phase during reconstruction, so a strong short-run `val/loss` here should be
   treated as a strong baseline, not automatically as the final best design.

Also note that CLASP itself defaults to
`output_format=magnitude_mask_phase_residual` in
[`src/deepaudio/model/clasp/model.py`](../src/deepaudio/model/clasp/model.py).

## Stage1 Results

Stage1 completed all 36 combinations.

Aggregate result by output format:

| output_format | mean val/loss | best val/loss | note |
| --- | ---: | ---: | --- |
| `magnitude_spectrum` | `0.141735` | `0.136559` | strong short-run baseline, keeps reference phase |
| `magnitude_mask_phase_residual` | `0.143272` | `0.135597` | explicit phase modeling, architecturally preferred |
| `complex_mask` | `0.147317` | `0.143566` | viable backup |
| `complex_spectrum` | `0.348739` | `0.253540` | clearly weak in this search |

Aggregate result by input format:

| input_format | mean val/loss | best val/loss |
| --- | ---: | ---: |
| `complex_spectrum` | `0.173477` | `0.137835` |
| `magnitude_spectrum` | `0.176850` | `0.135597` |
| `magnitude_phase` | `0.235470` | `0.145902` |

Aggregate result by residual attention:

| residual_attention | mean val/loss | best val/loss |
| --- | ---: | ---: |
| `se` | `0.189803` | `0.135597` |
| `eca` | `0.197182` | `0.136559` |
| `null` | `0.198812` | `0.138278` |

Best observed runs from Stage1:

| rank | input | output | attention | val/loss |
| ---: | --- | --- | --- | ---: |
| 1 | `magnitude_spectrum` | `magnitude_mask_phase_residual` | `se` | `0.135597` |
| 2 | `magnitude_spectrum` | `magnitude_spectrum` | `eca` | `0.136559` |
| 3 | `magnitude_spectrum` | `magnitude_spectrum` | `se` | `0.137056` |
| 4 | `complex_spectrum` | `magnitude_spectrum` | `eca` | `0.137835` |
| 5 | `complex_spectrum` | `magnitude_mask_phase_residual` | `eca` | `0.137841` |
| 6 | `magnitude_spectrum` | `magnitude_spectrum` | `null` | `0.138278` |

## Current Interpretation

Current conclusions that are strong enough to use for search pruning:

- drop `output=complex_spectrum` from the next round unless there is a specific
  reason to revisit it
- keep `output=magnitude_mask_phase_residual` as the main candidate because it
  can model phase explicitly
- keep `output=magnitude_spectrum` as a strong short-run baseline, but do not
  over-interpret it as the final winner because it reuses the reference phase
- keep `output=complex_mask` as a secondary candidate
- prefer `input=complex_spectrum` and `input=magnitude_spectrum`
- de-prioritize `input=magnitude_phase`
- prefer `residual_attention=se` or `eca`

In short:

- recommended output priority:
  `magnitude_mask_phase_residual`, `magnitude_spectrum`, `complex_mask`
- recommended input priority:
  `magnitude_spectrum`, `complex_spectrum`
- recommended attention priority:
  `se`, `eca`

## Current Stage2 Search

The current long-run follow-up stage keeps coverage across input/output pairs
instead of spending all GPUs on tiny attention differences within a single
family.

The six selected Stage2 configs are:

1. `magnitude_spectrum -> magnitude_spectrum, eca`
2. `magnitude_spectrum -> magnitude_mask_phase_residual, se`
3. `complex_spectrum -> magnitude_spectrum, eca`
4. `complex_spectrum -> magnitude_mask_phase_residual, eca`
5. `complex_spectrum -> complex_mask, se`
6. `magnitude_spectrum -> complex_mask, null`

What each Stage2 run is testing:

- `mspec -> mspec, eca`:
  tests whether the strong short-run magnitude-only baseline still holds after
  a longer run
- `mspec -> mmpr, se`:
  tests whether explicit phase modeling can beat `mspec -> mspec` under the
  same `magnitude_spectrum` input family
- `cspec -> mspec, eca`:
  tests whether richer complex input helps a simpler magnitude-only output
- `cspec -> mmpr, eca`:
  tests the strongest full spectral candidate among current settings
- `cspec -> cmask, se`:
  keeps `complex_mask` alive as a direct alternative to `mmpr`
- `mspec -> cmask, null`:
  checks whether `complex_mask` still works under a lighter setting instead of
  only under the strongest `cspec + attention` combination

This stage was started from scratch instead of resuming Stage1 checkpoints
because PyTorch 2.6 checkpoint loading currently hits a `weights_only=True`
compatibility issue in the Lightning restore path.

## What To Check Next

For the next tuning pass, do not rely on `val/loss` alone.

Priority checks:

- compare longer-run `val/loss` between `magnitude_spectrum` and
  `magnitude_mask_phase_residual`
- inspect separator metrics such as SDR and SI-SDR, not just training loss
- listen to samples before promoting `magnitude_spectrum` as the default output
- fix checkpoint resume compatibility if Stage2/Stage3 should continue from
  prior checkpoints instead of restarting
