from typing import Tuple, List, Sequence

import torch
from torch import Tensor
from einops import rearrange


def apply_bert_style_mask(
    input_ids: Tensor,
    mask: Tensor,
    mask_token_id: int,
    valid_ids: Sequence[int],
    ignore_index: int = -100,
):
    """
    BERT-style, i.e, [MASK] with p=0.8, random valid tokens with p=0.1, None with p=0.1

    Args:
        input_ids (Tensor): (b, *dims)

        target_mask (Tensor): (b, *dims)

    Returns:
        masked_input_ids (Tensor): (b, *dims)
        
        target_ids (Tensor): (b, *dims)
    """
    device = input_ids.device
    mask_positions = torch.nonzero(mask == 1, as_tuple=True)

    if len(mask_positions[0]) == 0:
        target_ids = torch.full_like(input_ids, ignore_index)
        return input_ids, target_ids

    decisions = torch.rand(len(mask_positions[0]), device=device)

    mask_token_mask = decisions < 0.8
    random_token_mask = (decisions >= 0.8) & (decisions < 0.9)
    # keep_mask = decisions >= 0.9

    masked_input_ids = input_ids.clone()

    if mask_token_mask.any():
        mask_pos = _select_positions(mask_positions, mask=mask_token_mask)
        masked_input_ids[mask_pos] = mask_token_id

    if random_token_mask.any():
        random_pos = _select_positions(mask_positions, mask=random_token_mask)
        n_random = random_pos[0].shape[0]
        random_tokens = _choices_valid_ids(n_random, valid_ids)
        masked_input_ids[random_pos] = random_tokens

    target_ids = torch.where(
        mask == 1,
        input_ids,
        ignore_index
    )
    return masked_input_ids, target_ids


def unmask_scatter(
    masked_seq: Tensor,
    mask: Tensor,
    target_seq: Tensor
):
    """
    Inverse operation of `masked_seq = target_seq[mask]`.
    
    Scatters the masked_sequence back into target_sequence according to the mask.
    
    Args:
        masked_sequence: [B, T_prime, C] tensor containing values to scatter
        mask: [B, T] boolean tensor where True indicates positions to fill
        target_sequence: [B, T, C] target tensor to scatter into
    
    Returns:
        [B, T, C] tensor with masked_sequence values scattered to masked positions
    """
    if masked_seq.ndim == 2:
        num_masked = mask.float().sum(dim=-1)
        num_masked_per_row = num_masked.mean()
        assert torch.allclose(num_masked, torch.ones_like(num_masked) * num_masked_per_row)
        masked_seq = rearrange(masked_seq, "(b t) c-> b t c", b=mask.shape[0])

    _, T_prime, C = masked_seq.shape
    B, T = mask.shape
    assert T == target_seq.shape[1], "Sequence lengths must match"
    assert mask.any(dim=1).all(), "Each batch must have at least one True in mask"
    assert (mask.sum(dim=1) == T_prime).all(), f"Mask sum {mask.sum(dim=1)} must equal T_prime={T_prime}"

    valid_seq_indices = mask.nonzero(as_tuple=True)[1].view(B, T_prime)
    valid_seq_indices = valid_seq_indices[..., None].expand(B, -1, C)
    return target_seq.to(masked_seq.dtype).scatter(1, valid_seq_indices, masked_seq)


def _choices_valid_ids(k: int, valid_ids: Sequence[int]) -> Tensor:
    indices = torch.multinomial(
        torch.ones(len(valid_ids)),
        num_samples=k,
        replacement=True
    )
    return valid_ids[indices]


def _select_positions(positions: List[Tensor], mask: Tensor) -> Tuple[Tensor, ...]:
    return tuple((position[mask] for position in positions))
