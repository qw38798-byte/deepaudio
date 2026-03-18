from typing import Any, Tuple, Callable, Optional
from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn
from einops import rearrange

from deepaudio.pl_module.utils import BasePLM
from deepaudio.model.protocol import Transformer


class AR(BasePLM, ABC):
    model: Transformer

    @abstractmethod
    def parse_batch(batch: Any) -> Tuple[Tensor, Tensor]:
        """
        _summary_

        Args:
            batch (Any): _description_

        Returns:
            input_ids (Tensor): (batch_size, seq_len, *)

            attention_mask (Tensor): (batch_size, seq_len)
        """
        ...

    def get_past_ids_and_mask(self, input_ids: Tensor, attention_mask: Optional[Tensor]) -> Tensor:
        return input_ids[:, :-1], attention_mask[:, :-1] if attention_mask is not None else None

    def get_future_ids(self, input_ids: Tensor) -> Tensor:
        return input_ids[:, 1:]

    @property
    @abstractmethod
    def embedding(self) -> Callable[[Tensor], Tensor]:
        """
        Return a callable object that map `input_ids` to `hidden_state`.

        input_ids (Tensor): (batch_size, *dims)

        hidden_state (Tensor): (batch_size, seq_len, hidden_size)
        """
        ...

    @property
    @abstractmethod
    def output_head(self) -> Callable[[Tensor], Tensor]:
        """
        Return a callable object that map `hidden_state` to `logits`.

        hidden_state (Tensor): (batch_size, seq_len, hidden_size)

        logits (Tensor): (batch_size, *dims, num_classes)
        """
        ...

    def compute_accuracy(self, logits: Tensor, label: Tensor):
        """
        `logits` is not rearranged, and call `decode_logits` first.

        Args:
            logits (Tensor): (batch_size, *dims, num_classes)

            label (Tensor): (batch_size, *dims)
        """
        with torch.no_grad():
            predict = logits.argmax(dim=-1)
            return (predict == label).float().mean()

    @property
    @abstractmethod
    def ignore_index(self):
        """
        Return the ignored index, usually the padding index.
        """
        ...

    def training_step(self, batch, *_):
        assert self.model.is_causal

        input_ids, attention_mask = self.parse_batch(batch)
        target_ids = self.get_future_ids(input_ids)
        past_ids, input_mask = self.get_past_ids_and_mask(input_ids, attention_mask)

        hidden_state = self.embedding(past_ids)
        hidden_state = self.model.forward(hidden_state, attention_mask=input_mask)
        logits = self.output_head(hidden_state)

        loss = nn.functional.cross_entropy(
            rearrange(logits, "b ... c -> b c ..."),
            target_ids,
            reduction="mean",
            ignore_index=self.ignore_index
        )

        self.log("loss", loss, prog_bar=True)
        self.log("accuracy", self.compute_accuracy(logits, target_ids), prog_bar=True)

        return {
            "loss": loss,
            "past_ids": past_ids,
            "target_ids": target_ids,
            "logits": logits
        }
# EOF