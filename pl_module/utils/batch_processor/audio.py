import torch
from torch import Tensor
from typing import Optional, Tuple

from .interfaces import BatchLayout, BatchProcessor, Remixer


class AudioMixer:
    def remix(self, tracks: Tensor):
        """
        Remixes the given tracks into a new set of tracks.
        The number of tracks to sum for each
        remixed track is chosen randomly from 1 to B (inclusive).

        Parameters:
            tracks: The tracks to remix, shape (B, ...).

        Returns:
            The remixed tracks, shape (B, ...).
        """
        device = tracks.device
        B = tracks.size(0)
        n_list = torch.randint(1, B+1, (B,), device=device)

        y = torch.zeros_like(tracks)

        for i, n in enumerate(n_list):
            indices = torch.randperm(B, device=device)[:n]
            y[i] = tracks[indices].sum(dim=0)
        return y


class AudioBatchProcessor(BatchProcessor):
    def __init__(
        self,
        remixer: Optional[Remixer] = None,
        batch_size: Optional[int] = None,
        origin_batch_type: BatchLayout = BatchLayout.ANONYMOUS,
        target_batch_type: BatchLayout = BatchLayout.ANONYMOUS,
    ):
        if remixer is None:
            remixer = AudioMixer()
        self.remixer = remixer
        self.batch_size = batch_size
        self.origin_batch_type = origin_batch_type
        self.target_batch_type = target_batch_type

    def parse(self, batch: Tuple[Tensor, ...]):
        match self.origin_batch_type:
            case BatchLayout.ANONYMOUS:
                waveform: Tensor = batch
                return dict(waveform=waveform)
            case BatchLayout.ATTRIBUTED:
                waveform, label = batch
                return dict(waveform=waveform, label=label)
            case BatchLayout.PAIR:
                waveform, sources = batch
                return dict(waveform=waveform, sources=sources)
            case BatchLayout.CONDITION:
                waveform, target, label = batch
                return dict(
                    waveform=waveform,
                    target=target,
                    condition=label,
                )

    def prepare(self, batch_dict):
        match self.target_batch_type:
            case BatchLayout.ANONYMOUS:
                return self._to_anonymous(batch_dict)
            case BatchLayout.ATTRIBUTED:
                return self._to_attributed(batch_dict)
            case BatchLayout.CONDITION:
                return self._to_condition(batch_dict)
            case _:
                raise ValueError(f"Unsupported target batch type: {self.target_batch_type}")

    def _to_attributed(self, batch_dict):
        raise NotImplementedError

    def _to_anonymous(self, batch_dict):
        match self.origin_batch_type:
            case BatchLayout.ANONYMOUS:
                return batch_dict
            case BatchLayout.ATTRIBUTED:
                return self._attributed_to_anonymous(batch_dict)
            case _:
                raise ValueError(f"Unsupported origin batch type: {self.origin_batch_type}")

    def _attributed_to_anonymous(self, batch_dict):
        raise NotImplementedError

    def _condition_to_anonymous(self, batch_dict):
        raise NotImplementedError

    def _to_condition(self, batch_dict):
        match self.origin_batch_type:
            case BatchLayout.CONDITION:
                return batch_dict
            case BatchLayout.ATTRIBUTED:
                return self._attributed_to_condition(batch_dict)
            case _:
                raise ValueError(f"Unsupported origin batch type: {self.origin_batch_type}")

    def _attributed_to_condition(self, batch_dict):
        raise NotImplementedError
# EOF