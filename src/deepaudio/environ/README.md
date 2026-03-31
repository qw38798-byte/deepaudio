# environ

Runtime environment configuration.
- Dataset/model environment setup
- Centralized switches for paths

## Policy

`deepaudio.environ` only reads environment variables. It does not contain
machine-specific default paths.

Team-shared defaults should live in a checked-in template script such as
`env.example.sh`. Personal paths should live in a local script such as
`local_env.sh`, which should not be committed.

## Required shared variables

- `DEEPAUDIO_DATASET_DIR`
- `DEEPAUDIO_WORKSPACE`
- `DEEPAUDIO_PRETRAINED`

Dataset-specific variables such as `MUSDBHQ_DATASET_DIR` or
`AUDIOSET_DATASET_DIR` override the shared defaults when set.

## Notes

- Existing constant names are kept for compatibility.
- New code should treat this module as an environment-reading layer, not a
  place for machine-specific hardcoded paths.
- Source the environment script before running training, notebooks, or
  preprocessing jobs.
