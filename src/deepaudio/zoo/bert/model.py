from modelscope import BertTokenizer, BertModel

import torch
from torch import nn, Tensor

from deepaudio.protocol.model import LLM


class BERT(nn.Module, LLM):
    def __init__(
        self,
        version: str = "bert-base-uncased",
    ):
        super().__init__()

        self.tokenizer = BertTokenizer.from_pretrained(f'google-bert/{version}')
        self.model = BertModel.from_pretrained(f"google-bert/{version}")
        self._device_buffer = nn.Buffer(torch.zeros())

    @property
    def device(self):
        return self._device_buffer.device

    def encode(self, text) -> Tensor:
        encoded_input = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors='pt',
        )

        encoded_input = self._move_obj_to(encoded_input, self.device)
        output = self.model(**encoded_input)
        return output.last_hidden_state
# EOF