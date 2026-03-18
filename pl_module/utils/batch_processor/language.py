from typing import Dict, List, Literal

import torch
from torch import Tensor

from .interfaces import BatchProcessor

from transformers import AutoTokenizer


class NLPBatchProcessor(BatchProcessor):
    def create_collate_fn(
        self,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        fields: List[Literal["input_ids", "token_type_ids", "attention_mask"]] = None
    ):
        if fields is None:
            fields = ["input_ids", "attention_mask"]

        def collate_fn(batch):
            collated_batch = {}

            for field in fields:
                if field not in batch[0]:
                    continue

                field_values = []
                for item in batch:
                    value = item[field]
                    if isinstance(value, list):
                        value = torch.tensor(value, dtype=torch.long)
                    if len(value) > max_length:
                        value = value[:max_length]
                    field_values.append(value)

                match field:
                    case 'input_ids':
                        padding_value = tokenizer.pad_token_id
                    case 'attention_mask':
                        padding_value = 0
                    case 'token_type_ids':
                        padding_value = 0
                    case 'labels':
                        padding_value = -100
                    case _:
                        raise NotImplementedError(f"filed: {field}")

                padded_field, _ = torch.nn.utils.rnn.pad_packed_sequence(
                    torch.nn.utils.rnn.pack_sequence(field_values, enforce_sorted=False),
                    batch_first=True,
                    padding_value=padding_value
                )
                collated_batch[field] = padded_field
            return collated_batch
        return collate_fn

    def parse(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return batch

    def prepare(self, batch_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return batch_dict
# EOF