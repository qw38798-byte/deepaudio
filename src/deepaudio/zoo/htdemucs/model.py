import torch
from torch import nn, Tensor
from einops import rearrange

from deepaudio.environ.zoo import HTDEMUCS_PATH
from deepaudio.model.factory import load_onnx_model

from .utils import Preprocessor


class HTDemucs(nn.Module):

    def __init__(self, device="cuda"):
        super().__init__()

        self.preprocessor = Preprocessor()

        self.session = load_onnx_model(
            "checkpoint/htdemucs_6s.onnx",
            device=device,
        )

        self.sources = ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano']

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        ndim = x.ndim

        stft_output = self.preprocessor.stft(x)

        if ndim == 2:
            x = x.unsqueeze(0)

        predicted = self.session.run(
            None,
            {
                "stft_input": stft_output.spectrogram.numpy(),
                "raw_audio": x.numpy()
            }
        )[0]

        # print(predicted)

        return {
            source: self.preprocessor.istft(
                torch.from_numpy(predicted[:, i*4: (i+1)*4]),
                stft_output
            )
            for i, source in enumerate(self.sources)
        }
# EOF