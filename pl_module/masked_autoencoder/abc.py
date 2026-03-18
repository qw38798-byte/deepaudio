from typing import Any, Tuple, Callable
from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn
from einops import rearrange

from deepaudio.pl_module.utils import BasePLM
from deepaudio.model.protocol import Transformer


class MAE(BasePLM, ABC):
    model: Transformer

    @abstractmethod
    def parse_batch(batch: Any) -> Tuple[Tensor, Tensor]:
        """
        Parse a batch of data and return input_ids and attention_mask.

        input_ids is a tensor of shape (batch_size, *), where * is the
        dimensionality of the input data.

        attention_mask is a tensor of shape (batch_size, *), where 1 denotes
        a valid token and 0 denotes an invalid token.

        Args:
            batch (Any): A batch of data.

        Returns:
            input_ids (Tensor): A tensor of shape (batch_size, *).
            
            attention_mask (Optional[Tensor]): A tensor of shape (batch_size, *).
        """
        ...

    @abstractmethod
    def create_mask(
        self,
        atttention_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        _summary_

        Args:
            atttention_mask (Tensor): _description_

        Returns:
            target_mask (Tensor): _description_
        """
        ...

    @abstractmethod
    def apply_mask(self, input_ids: Tensor, target_mask: Tensor) -> Tuple[Tensor, Tensor]:
        """
        _summary_

        Args:
            input_ids (Tensor): _description_

            target_mask (Tensor): _description_

        Returns:
            masked_input_ids (Tensor): _description_

            target_seq (Tensor): _description_
        """
        ...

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

    def loss_fn(self, logits: Tensor, target_seq: Tensor):
        return nn.functional.cross_entropy(
            rearrange(logits, "b ... c -> b c ..."),
            target_seq,
            reduction="mean",
            ignore_index=self.ignore_index
        )

    def training_step(self, batch, *_):
        assert not self.model.is_causal

        input_ids, attention_mask = self.parse_batch(batch)
        target_mask = self.create_mask(
            attention_mask if attention_mask is not None
            else torch.ones_like(input_ids, dtype=torch.bool)
        )
        masked_input_ids, target_seq = self.apply_mask(input_ids, target_mask)

        hidden_state = self.embedding(masked_input_ids)
        hidden_state = self.model.forward(hidden_state, attention_mask=attention_mask)
        logits = self.output_head(hidden_state) # (batch_size, *dims, num_classes)

        loss = self.loss_fn(logits, target_seq)

        self.log("loss", loss, prog_bar=True)
        self.log("accuracy", self.compute_accuracy(logits, target_seq), prog_bar=True)

        return {
            "loss": loss,
            "input_ids": input_ids,
            "masked_input_ids": masked_input_ids,
            "logits": logits
        }
# EOF