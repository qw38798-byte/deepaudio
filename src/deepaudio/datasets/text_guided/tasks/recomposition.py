from deepaudio.protocol.dataset import AudioDataset, SampleSchema

from .abc import Task
from .registry import TaskRegistry
from ..handler import Handler
from ..protocol import TaskName, Triplet
from ..types import TO_PRIMARY


@TaskRegistry.register(TaskName.RECOMPOSITION)
class RecompositionTask(Task):
    def __init__(self, handler: Handler | None = None):
        super().__init__(handler=handler)

    def build_triplet(self, dataset: AudioDataset) -> Triplet:
        if dataset.schema not in {SampleSchema.MIXTURE, SampleSchema.STACKED}:
            raise ValueError(
                "RecompositionTask requires dataset.schema to be Schema.MIXTURE "
                "or Schema.STACKED so the missing source comes from the same sample."
            )

        index = self.handler.rng.randrange(len(dataset))
        bundle = dataset[index]

        if dataset.schema == SampleSchema.STACKED:
            stacked_waveforms = bundle.waveform
            target_waveform = stacked_waveforms.sum(dim=0)
            named_waveforms = dataset.to_named_waveforms(stacked_waveforms)
        else:
            target_waveform = bundle.waveform
            named_waveforms = self.handler._separate(target_waveform)

        if not named_waveforms:
            raise ValueError("no source waveforms available for recomposition")

        source, source_waveform = self.handler.rng.choice(list(named_waveforms.items()))
        input_waveform = target_waveform - source_waveform

        return Triplet(
            input_waveform=input_waveform,
            prompt=self._prompt(source),
            target_waveform=target_waveform,
        )

    @staticmethod
    def _source_text(source: str) -> str:
        canonical_source = TO_PRIMARY.get(source, source)
        return str(canonical_source).lower()

    def _prompt(self, source: str) -> str:
        source_text = self._source_text(source)
        return f"Please complete this audio by adding the {source_text}."
# EOF
