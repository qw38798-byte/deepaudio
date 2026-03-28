import random

from deepaudio.protocol.dataset import AudioDataset

from .abc import Task
from .registry import TaskRegistry
from ..handler import Handler
from ..protocol import Request, Triplet, TaskName


@TaskRegistry.register(TaskName.INPAINTING)
class InpaintingTask(Task):
    def __init__(
        self,
        handler: Handler | None = None,
        min_mask_ratio: float = 0.2,
        max_mask_ratio: float | None = 0.5,
    ):
        super().__init__(handler=handler)
        self.request = Request(
            primary_schema=None,
            requires_context=False,
            requires_metadata=False,
        )
        self.min_mask_ratio = min_mask_ratio
        self.max_mask_ratio = max_mask_ratio

    def build_triplet(self, dataset: AudioDataset) -> Triplet:
        bundle_set = self.handler.handle(self.request, dataset=dataset)
        if bundle_set.primary is None:
            raise ValueError("handler returned no primary bundle for inpainting")

        target_waveform = bundle_set.primary.waveform
        sample_rate = dataset.sample_rate
        start_sample, end_sample = self._sample_mask_region(
            num_samples=target_waveform.size(-1),
            sample_rate=sample_rate,
        )

        input_waveform = target_waveform.clone()
        input_waveform[:, start_sample:end_sample] = 0

        return Triplet(
            input_waveform=input_waveform,
            prompt=self._prompt(
                start_second=start_sample / sample_rate,
                end_second=end_sample / sample_rate,
            ),
            target_waveform=target_waveform,
        )

    def _sample_mask_region(
        self,
        *,
        num_samples: int,
        sample_rate: int,
    ) -> tuple[int, int]:
        min_mask_samples = max(1, int(round(self.min_mask_ratio * sample_rate)))
        max_mask_samples = max(1, int(round(self.max_mask_ratio * num_samples)))

        mask_samples = random.randint(min_mask_samples, max_mask_samples)
        max_start = max(0, num_samples - mask_samples)
        start_sample = random.randint(0, max_start)
        end_sample = start_sample + mask_samples
        return start_sample, end_sample

    @staticmethod
    def _format_second(second: float) -> str:
        return f"{second:.2f}".rstrip("0").rstrip(".")

    def _prompt(self, *, start_second: float, end_second: float) -> str:
        start_text = self._format_second(start_second)
        end_text = self._format_second(end_second)
        return (
            f"Please complete the segment in this audio from second "
            f"{start_text} to second {end_text}."
        )
