from torch import nn, Tensor


class Embedding(nn.Module):
    def __init__(
        self,
        num_codebooks: int,
        codebook_size: int,
        embedding_dim: int,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=num_codebooks*codebook_size,
            embedding_dim=embedding_dim,
        )

    def forward(self, indices: Tensor):
        # b t k
        ...
