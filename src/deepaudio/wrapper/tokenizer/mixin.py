from typing import Dict, Optional

import torch
from torch import Tensor

from deepaudio.protocol.model import Codec


class CodebookMixin:
    model: Codec
    num_channels: int
    num_codebooks: int
    codebook_dim: int

    @property
    def extra_dims(self):
        return (self.num_codebooks,)

    def forward(self, waveform: Tensor):
        assert waveform.ndim == 3
        return self.model.encode(waveform)

    def decode(self, z: Tensor) -> Tensor:
        return self.model.decode(z)

    def indices_to_codes(self, indices: Tensor, special_ids_map: Optional[Dict[int, Tensor]] = None) -> Tensor:
        # indices: (b t k)
        if special_ids_map is not None:
            special_ids = [int(key) for key in special_ids_map.keys()]
            special_masks = torch.stack([indices == special_id for special_id in special_ids])
            total_special_mask = special_masks.any(dim=0)
            # Replace special_ids with 0
            indices = torch.where(total_special_mask, 0, indices)

        codes = self.model.indices_to_codes(indices)

        if special_ids_map is not None:
            codes = torch.where(total_special_mask[..., None], 0, codes)
            for t, special_mask in enumerate(special_masks):
                codes = codes + torch.where(special_mask[..., None], special_ids_map[str(special_ids[t])], 0)
        return codes # b t k d

    def indices_to_embedding(self, indices, special_ids_map = None):
        codes = self.indices_to_codes(indices, special_ids_map)
        return self.model.project_codes(codes)

    def project_codes(self, codes):
        return self.model.project_codes(codes)
# EOF
