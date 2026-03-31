import random

from deepaudio.protocol.dataset import AudioDataset, MetadataKey, SampleSchema

from .abc import Task
from .registry import TaskRegistry
from ..handler import Handler
from ..protocol import Request, Triplet, TaskName
from ..types import TO_PRIMARY


@TaskRegistry.register(TaskName.SEPARATION)
class SeparationTask(Task):
    def __init__(self, handler: Handler | None = None):
        super().__init__(handler=handler)

        self.request = Request(
            primary_schema=SampleSchema.MIXTURE,
            context_schema=SampleSchema.DRY,
            requires_context=True,
            requires_metadata=True,
        )

    def build_triplet(self, dataset: AudioDataset) -> Triplet:
        bundle_set = self.handler.handle(self.request, dataset=dataset)
        if bundle_set.primary is None:
            raise ValueError("handler returned no primary bundle for separation")
        if not bundle_set.contexts:
            raise ValueError("handler returned no context bundles for separation")

        input_waveform = bundle_set.primary.waveform
        target_bundle = random.choice(bundle_set.contexts)
        target_waveform = target_bundle.waveform
        source = target_bundle.metadata[MetadataKey.SOURCE]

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
        return f"Please separate the {source_text} from this audio."
# EOF
