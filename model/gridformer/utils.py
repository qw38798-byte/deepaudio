from torch import nn, Tensor


class FFN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_deep_embeddings: int = None,
        deep_embed_level: int = 1,
    ):
        super().__init__()

        self.deep_embed_level = deep_embed_level

        self.fc1 = nn.Linear(hidden_size, 4 * hidden_size)
        self.act1 = nn.SiLU()
        self.fc2 = nn.Linear(4 * hidden_size, hidden_size)

        if num_deep_embeddings is not None:
            match deep_embed_level:
                case 1:
                    embed_dim = hidden_size
                case 2:
                    embed_dim = 4 * hidden_size
                case _:
                    raise ValueError("deep_embed_level must be 1 or 2")
            self.deep_embed = nn.Embedding(num_deep_embeddings, embed_dim)
            self.deep_embed.weight.data.fill_(1.)
        else:
            self.deep_embed = None

    def forward(self, x: Tensor, indices: Tensor = None):
        if indices is None and self.deep_embed is not None:
            raise ValueError("indices should not be None when num_deep_embeddings is not None.")

        if self.deep_embed is not None:
            match self.deep_embed_level:
                case 1:
                    return self._forward_level_1(x, indices)
                case 2:
                    return self._forward_level_2(x, indices)
                case _:
                    raise ValueError("deep_embed_level must be 1 or 2")

        x = self.fc1(x)
        x = self.act1(x)
        x = self.fc2(x)
        return x

    def _forward_level_1(self, x: Tensor, indices: Tensor):
        x = self.fc1(x)
        x = self.act1(x)
        x = self.fc2(x)
        return x * self.deep_embed(indices)

    def _forward_level_2(self, x: Tensor, indices: Tensor):
        x = self.fc1(x)
        x = self.act1(x)
        x = x * self.deep_embed(indices)
        x = self.fc2(x)
        return x
