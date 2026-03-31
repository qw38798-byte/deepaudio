from typing import Optional, Dict, List, Tuple, overload

import torch
from torch import nn, Tensor
from einops import rearrange

from src.deepaudio.loss.single.info_nce import InfoNCE

from .types import TaskType
from .functional import unmask_scatter, apply_bert_style_mask
from .plot import plot_grid


class MaskedAutoEncoder(nn.Module):
    plot_grid = staticmethod(plot_grid)
    apply_bert_style_mask = staticmethod(apply_bert_style_mask)
    unmask_scatter = staticmethod(unmask_scatter)
    def __init__(
        self,
        task_heads: Dict[TaskType, nn.Module],
        mask_ratio: float = 0.75,
        task_losses: Optional[Dict[TaskType, nn.Module]] = None,
    ):
        super().__init__()

        self.task_heads = nn.ModuleDict(task_heads)

        self.mask_ratio = mask_ratio

        if task_losses is None:
            task_losses = nn.ModuleDict({
                TaskType.REG: nn.MSELoss(),
                TaskType.CLS: nn.CrossEntropyLoss(),
                TaskType.INFO_NCE: InfoNCE()
            })
        self.task_losses = task_losses

    @overload
    def create_mask(self, attention_mask: Tensor) -> Tensor:
        """
        _summary_

        Args:
            attention_mask (Tensor): (b, *dims)

        Returns:
            mask (Tensor): (b, *dims)
        """
        ...

    @overload
    def create_mask(self, mask_shape: Tuple[int, ...], device="cpu") -> Tensor:
        """
        _summary_

        Args:
            mask_shape (Tuple[int, ...]): (b, *dims)

            device (str, optional): _description_. Defaults to "cpu".
            
        Returns:
            mask (Tensor): (b, *dims)
        """
        ...

    def create_mask(self, attention_mask: Tensor | Tuple[int, int], device="cpu"):
        if isinstance(attention_mask, Tensor):
            B, *DIMS = attention_mask.shape
            if attention_mask.ndim > 2:
                attention_mask = rearrange(attention_mask, "b ... -> b (...)")
            mask = _create_mask_impl(attention_mask, self.mask_ratio)
            return mask.view(B, *DIMS)
        else:
            mask_shape = attention_mask
            mask = torch.ones(mask_shape, dtype=torch.bool, device=device).flatten(1)
            B, seq_len = mask.shape
            for i in range(B):
                num_masked_ids = max(1, int(seq_len * self.mask_ratio))
                selected_indices = torch.randperm(seq_len, device=device)[:num_masked_ids]
                mask[i, selected_indices] = 0
            return mask.view(*mask_shape)

    def compute_regression_loss(
        self,
        masked_representation: Tensor,
        target_embedding: Tensor,
        return_prediction: bool = False,
    ):
        predicted_patches = self.task_heads[TaskType.REG](masked_representation)
        loss_fn = self.task_losses[TaskType.REG]
        loss = loss_fn(predicted_patches, target_embedding)
        if return_prediction:
            return loss, predicted_patches
        return loss

    def compute_classification_loss(
        self,
        masked_representation: Tensor,
        masked_token_label: Tensor,
    ):
        predicted_patches = self.task_heads[TaskType.CLS](masked_representation)
        loss_fn = self.task_losses[TaskType.CLS]
        return loss_fn(predicted_patches, masked_token_label)

    def compute_info_nce_loss(
        self,
        masked_representation: Tensor,
        positive_embedding: Tensor,
        negative_embedding: Tensor,
    ):
        predicted_patches = self.task_heads[TaskType.INFO_NCE](masked_representation)
        loss_fn = self.task_losses[TaskType.INFO_NCE]
        return loss_fn(predicted_patches, positive_embedding, negative_embedding)

    def compute_all_losses(
        self,
        masked_representation: Tensor,
        target_embedding: Optional[Tensor] = None,
        masked_token_label: Optional[Tensor] = None,
        negative_embedding: Optional[Tensor] = None,
        objectives: List[TaskType] = None,
    ) -> Dict[TaskType, Tensor]:
        """Compute the multi-task loss of Masked Autoencoder.
        
        Args:
            masked_representations: Shape: (num_masked_tokens, hidden_size).
                Encoder output for masked tokens. 
            
            visible_embeddings: Shape: (num_masked_tokens, embedding_dim).
                Embeddings of visible patches, used as regression targets and positive samples for contrastive loss. 
             
            masked_token_labels: Shape: (num_masked_tokens,).
                Ground truth labels for masked tokens (if classification is needed). 
            
            negative_embeddings: Shape: (num_negative_samples, embedding_dim).
                Negative samples for contrastive loss (InfoNCE). 
            
            objectives: List of loss objectives to compute. 
        
        Returns:
            A dictionary mapping loss types (MAE_LOSS) to computed loss tensors.
            
            results:
                - predictions (Optional[Tensor]): Predicted patches for regression task.
        """
        losses = {}

        if objectives is None:
            objectives = self.objectives

        if TaskType.REG in objectives:
            losses[TaskType.REG], prediction = self.compute_regression_loss(
                masked_representation, target_embedding, return_prediction=True
            )

        if TaskType.CLS in objectives:
            losses[TaskType.CLS] = self.compute_classification_loss(masked_representation, masked_token_label)

        if TaskType.INFO_NCE in objectives:
            losses[TaskType.INFO_NCE] = self.compute_info_nce_loss(masked_representation, target_embedding, negative_embedding)
        return losses, dict(prediction=prediction)

    @property
    def objectives(self):
        return list(self.task_heads.keys())


def _create_mask_impl(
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

    return valid_mask
# EOF