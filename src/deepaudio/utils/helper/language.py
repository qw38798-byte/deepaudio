from enum import StrEnum, auto
from typing import Callable, TypeAlias

import torch
from torch import nn, Tensor

from .utils import move_batch


Prompt: TypeAlias = str
Device: TypeAlias = str


class LlmType(StrEnum):
    BERT = auto()


class LanguageHelper(nn.Module):
    def __init__(
        self,
        language_model_type: LlmType = LlmType.BERT,
        frozen: bool = True,
    ):
        super().__init__()

        self.init_language_model(language_model_type)

        self.frozen = frozen
        if frozen:
            for param in self._model.parameters():
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            # Keep helper state consistent with caller, but force backbone LM to eval.
            self.model.eval()
        return self

    def init_language_model(
        self,
        language_model_type: LlmType = LlmType.BERT
    ):
        match language_model_type:
            case LlmType.BERT:
                from modelscope import BertTokenizer, BertModel
                tokenizer = BertTokenizer.from_pretrained('google-bert/bert-base-uncased')
                model = BertModel.from_pretrained("google-bert/bert-base-uncased")
                def parse(text: str, device: str) -> Tensor:
                    encoded_input = tokenizer(
                        text,
                        padding="max_length",
                        truncation=True,
                        max_length=64,
                        return_tensors='pt',
                    )
                    encoded_input = move_batch(encoded_input, device)
                    if self.frozen:
                        with torch.no_grad():
                            output = model(**encoded_input)
                    else:
                        output = model(**encoded_input)
                    return output.last_hidden_state

                self._model = model
                self._parse = parse
            case _:
                raise NotImplementedError(f"{language_model_type} not implemented")

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def parse(self) -> Callable[[Prompt, Device], Tensor]:
        return self._parse
# EOF
