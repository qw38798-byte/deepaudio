import torch

from deepaudio.protocol.dataset import TaskType, Bundle, SampleSchema, MetadataKey


class TaskAwareCollateFn:
    def __init__(
        self,
        task_type: TaskType,
    ):
        self.task_type = task_type

    def _for_music_source_separation(self, sample_list: list[Bundle]):
        # Each sample is assumed to be:
        # waveform = ...
        # schema = SampleSchema.STACKED
        # metadata = {
        #   "sources": [
        #       "bass", "drums", "other", "vocals"
        #   ],
        #   ...
        # }
        # Returns: mixture, named_sources
        SOURCES = sample_list[0].metadata[MetadataKey.SOURCES]
        mixtures = []
        named_sources = { source: [] for source in SOURCES}
        for sample in sample_list:
            assert sample.schema == SampleSchema.STACKED
            assert sample.waveform.ndim == 3, f"Waveform must be 3D (num_sources, num_channels, num_samples), got {sample.waveform.shape}"
            mixture = sample.waveform.sum(dim=0)
            mixtures.append(mixture)
            for i, source in enumerate(SOURCES):
                named_sources[source].append(sample.waveform[i])

        return torch.stack(mixtures), {
            f"{source}": torch.stack(named_sources[source])
            for source in SOURCES
        }

    def __call__(self, sample_list: tuple[Bundle]):
        match self.task_type:
            case TaskType.MUSIC_SOURCE_SEPARATION:
                return self._for_music_source_separation(sample_list)
            case _:
                raise ValueError(f"Unknown task type: {self.task_type}")
# EOF
