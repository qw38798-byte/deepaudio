import torch
from torch import nn, Tensor

from deepaudio.protocol.model import LLM, Codec

from deepaudio.module.attention import Attention


class Generator(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        max_length: int,
        **attn_kwargs
    ):
        super().__init__()

        self.text_proj = nn.LazyLinear(hidden_size)
        self.audio_proj = nn.LazyLinear(hidden_size)

        self.prototype = nn.Parameter(torch.empty(
            max_length, hidden_size,
        ))

        self.proto_to_text = Attention(
            hidden_size=hidden_size,
            causal=False,
            rope_theta=None,
            **attn_kwargs
        )

        self.text_to_proto = Attention(
            hidden_size=hidden_size,
            causal=False,
            rope_theta=None,
            **attn_kwargs
        )

        self.audio_to_proto = Attention(
            hidden_size=hidden_size,
            causal=False,
            rope_theta=None,
            **attn_kwargs
        )

    def reset_parameters(self):
        with torch.no_grad():
            torch.nn.init.kaiming_normal_(self.prototype)

    def generate(
        self,
        text: str | list[str], # b t_1 d
        text_model: LLM,
        audio: Tensor | None = None, # b t_2 d
        audio_model: Codec | None = None,
    ):
        text_embedding = text_model.encode(text)
        text_embedding = self.text_proj(text_embedding)
        prototype = self.prototype.expand(text_embedding.shape[0], -1)

        text_embedding, *_ = self.proto_to_text.forward(
            q=prototype,
            k=text_embedding,
            v=text_embedding,
        )

        hidden_states = self.text_to_proto.forward(
            q=text_embedding,
            k=prototype,
            v=prototype,
        )

        if audio is not None:
            encode_result = audio_model.encode(audio)
            audio_embedding = encode_result.quantized_latents
            audio_embedding = self.audio_proj(audio_embedding)

            hidden_states, *_ = self.audio_to_proto.forward(
                q=audio_embedding,
                k=hidden_states,
                v=hidden_states,
            )
        else:
            assert audio_model is None

        return hidden_states
