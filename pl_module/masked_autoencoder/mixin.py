from typing import Optional, Tuple, List
from abc import ABC, abstractmethod

import torch
from torch import Tensor
from einops import rearrange


class RandomMaskMixin(ABC):
    _mask_ratio: Optional[float] = None

    def set_mask_ratio(self, mask_ratio: float):
        assert mask_ratio < 1, f"mask_ratio = {mask_ratio}"
        self._mask_ratio = mask_ratio

    def create_mask(self, attention_mask: Optional[Tensor]):
        """
        _summary_

        Args:
            attention_mask (Tensor): (b, d_1, ..., d_k)

        Returns:
            target_mask (Tensor): (b, d_1, ..., d_k)
        """
        B, *DIMS = attention_mask.shape
        if attention_mask.ndim > 2:
            attention_mask = rearrange(attention_mask, "b ... -> b (...)")
        mask = create_mask(attention_mask, self._mask_ratio)
        return mask.view(B, *DIMS)

    @property
    @abstractmethod
    def mask_token_id(self):
        ...

    @property
    @abstractmethod
    def ignore_index(self):
        ...

    @property
    @abstractmethod
    def valid_ids(self):
        ...

    def choices_valid_ids(self, k: int) -> Tensor:
        indices = torch.multinomial(
            torch.ones(len(self.valid_ids)),
            num_samples=k,
            replacement=True
        )
        return self.valid_ids[indices]

    def apply_mask(self, input_ids: Tensor, target_mask: Tensor):
        """
        BERT-style, i.e, [MASK] with p=0.8, random valid tokens with p=0.1, None with p=0.1

        Args:
            input_ids (Tensor): (b, d_1, ..., d_k)

            target_mask (Tensor): (b, d_1, ..., d_k)

        Returns:
            masked_input_ids (Tensor): (b, d_1, ..., d_k)
            
            target_ids (Tensor): (b, d_1, ..., d_k)
        """
        device = input_ids.device
        mask_positions = torch.nonzero(target_mask == 1, as_tuple=True)

        if len(mask_positions[0]) == 0:
            target_ids = torch.full_like(input_ids, self.ignore_index)
            return input_ids, target_ids

        decisions = torch.rand(len(mask_positions[0]), device=device)

        mask_token_mask = decisions < 0.8
        random_token_mask = (decisions >= 0.8) & (decisions < 0.9)
        # keep_mask = decisions >= 0.9

        masked_input_ids = input_ids.clone()

        if mask_token_mask.any():
            mask_pos = _select_positions(mask_positions, mask=mask_token_mask)
            masked_input_ids[mask_pos] = self.mask_token_id

        if random_token_mask.any():
            random_pos = _select_positions(mask_positions, mask=random_token_mask)
            n_random = random_pos[0].shape[0]
            random_tokens = self.choices_valid_ids(n_random)
            masked_input_ids[random_pos] = random_tokens

        target_ids = torch.where(
            target_mask == 1,
            input_ids,
            self.ignore_index
        )
        return masked_input_ids, target_ids


def create_mask(
    attention_mask: Tensor,
    mask_ratio: float
):
    valid_mask = attention_mask.clone()

    B = attention_mask.size(0)
    for i in range(B):
        valid_positions = torch.nonzero(attention_mask[i])

        num_valid = len(valid_positions)
        num_mask = max(1, int(num_valid * mask_ratio))

        selected_indices = torch.randperm(num_valid, device=attention_mask.device)[:num_mask]
        mask_indices = valid_positions[selected_indices]

        valid_mask[i, mask_indices] = 0

    mask = attention_mask ^ valid_mask
    return mask


def _select_positions(positions: List[Tensor], mask: Tensor) -> Tuple[Tensor, ...]:
    return tuple((position[mask] for position in positions))
# EOF