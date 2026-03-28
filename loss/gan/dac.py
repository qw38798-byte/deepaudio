from typing import Tuple, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchaudio.functional import resample
from torchaudio.transforms import Spectrogram
from einops import rearrange

from deepaudio.module import ActType
from deepaudio.module.block import ConvBlock

from .mixin import GANMixin
from .types import GanType


BANDS = (0.1, 0.25, 0.5, 0.75)


def _WNConv(*args, **kwargs):
    return ConvBlock(*args, **kwargs, weight_norm=True, norm_type=None, act_type=None)


def _ConvBlock(*args, **kwargs):
    return ConvBlock(
        *args, **kwargs,
        norm_type=None, act_type=ActType.LEAKY_RELU,
        pre_norm=False, weight_norm=True
    )


class MPD(nn.Module):
    def __init__(
        self,
        in_channels: int,
        period: int,
        dim: int = 32
    ):
        super().__init__()

        self.in_channels = in_channels
        self.period = period
        self.dim = dim

        self.conv_list = nn.ModuleList([
            _ConvBlock(2, self.in_channels, self.dim, (5, 1), (3, 1), padding=(2, 0)),
            _ConvBlock(2, self.dim, 4*self.dim, (5, 1), (3, 1), padding=(2, 0)),
            _ConvBlock(2, 4*self.dim, 16*self.dim, (5, 1), (3, 1), padding=(2, 0)),
            _ConvBlock(2, 16*self.dim, 32*self.dim, (5, 1), (3, 1), padding=(2, 0)),
            _ConvBlock(2, 32*self.dim, 32*self.dim, (5, 1), 1, padding=(2, 0)),
        ])

        self.conv_post = _WNConv(2, 32*self.dim, self.in_channels, kernel_size=(3, 1), padding=(1, 0))

    def pad_to_period(self, x: Tensor):
        t = x.shape[-1]
        x = F.pad(x, (0, -t % self.period), mode="reflect")
        return x

    def forward(self, x):
        fmap = []

        x = self.pad_to_period(x)
        x = rearrange(x, "b c (l p) -> b c l p", p=self.period)

        for layer in self.conv_list:
            x = layer(x)
            fmap.append(x)

        x = self.conv_post(x)
        fmap.append(x)

        return fmap


class MSD(nn.Module):
    def __init__(
        self,
        in_channels: int,
        sample_rate: int = 1,
        origin_sample_rate: int = 44100,
        dim: int = 16,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.sample_rate = sample_rate
        self.origin_sample_rate = origin_sample_rate
        self.dim = dim

        self.conv_list = nn.ModuleList([
            _ConvBlock(1, self.in_channels, self.dim, 15, 1, 7),
            _ConvBlock(1, self.dim, self.dim*4, 41, 4, 20, groups=4),
            _ConvBlock(1, self.dim*4, self.dim*16, 41, 4, 20, groups=16, ),
            _ConvBlock(1, self.dim*16, self.dim*64, 41, 4, 20, groups=64),
            _ConvBlock(1, self.dim*64, self.dim*64, 41, 4, 20, groups=256),
            _ConvBlock(1, self.dim*64, self.dim*64, 5, 1, 2),
        ])

        self.conv_post = _WNConv(1, self.dim*64, self.in_channels, 3, 1, 1)

    def resample(self, x: Tensor):
        return resample(x, self.origin_sample_rate, self.sample_rate)

    def forward(self, x):
        x = self.resample(x)

        fmap = []

        for layer in self.conv_list:
            x = layer(x)
            fmap.append(x)

        x = self.conv_post(x)
        fmap.append(x)

        return fmap


class MRD(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_fft: int,
        hop_factor: float = 0.25,
        band_ratios: Tuple[float, ...] = BANDS,
        dim: int = 32,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.n_fft = n_fft
        self.hop_factor = hop_factor
        self.dim = dim

        self.stft = Spectrogram(
            n_fft=self.n_fft,
            hop_length=int(self.hop_factor * self.n_fft),
            power=None,
        )

        n_fft = self.n_fft // 2 + 1
        self.bands = [int(b * n_fft) for b in band_ratios]

        _conv_list = lambda: nn.ModuleList([
            _ConvBlock(2, 2 * self.in_channels, self.dim, (3, 9), (1, 1), padding=(1, 4)),
            _ConvBlock(2, self.dim, self.dim, (3, 9), (1, 2), padding=(1, 4)),
            _ConvBlock(2, self.dim, self.dim, (3, 9), (1, 2), padding=(1, 4)),
            _ConvBlock(2, self.dim, self.dim, (3, 9), (1, 2), padding=(1, 4)),
            _ConvBlock(2, self.dim, self.dim, (3, 3), (1, 1), padding=(1, 1)),
        ])

        self.band_conv_list = nn.ModuleList([
            _conv_list() for _ in range(len(band_ratios))
        ])

        self.conv_post = _WNConv(2, self.dim, self.in_channels, kernel_size=(3, 3), padding=(1, 1))

    def split_into_bands(self, x: Tensor):
        spectrogram = self.stft(x)
        spectrogram = torch.view_as_real(spectrogram)
        x = rearrange(spectrogram, "b c f t p -> b (c p) t f")
        return torch.tensor_split(x, self.bands, dim=-1)

    def forward(self, x: Tensor):
        x_bands = self.split_into_bands(x)

        x_list = []
        fmap = []

        for band, stack in zip(x_bands, self.band_conv_list):
            for layer in stack:
                band = layer(band)
                fmap.append(band)
            x_list.append(band)

        x = torch.cat(x_list, dim=-1)
        x = self.conv_post(x)
        fmap.append(x)

        return fmap


class Discriminator(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        msd_dim: int = 16,
        mpd_dim: int = 32,
        mrd_dim: int = 32,
        sample_rate_list: Tuple[float] = (),
        period_list: Tuple[int] = (2, 3, 5, 7, 11),
        n_fft_list: Tuple[int] = (2048, 1024, 512),
        orgin_sample_rate: int = 44100,
        band_ratios: Tuple[float] = BANDS,
    ):
        super().__init__()

        discs = []

        discs += [MSD(
            in_channels=in_channels,
            sample_rate=sample_rate,
            origin_sample_rate=orgin_sample_rate,
            dim=msd_dim
        ) for sample_rate in sample_rate_list]

        discs += [MPD(in_channels, period, dim=mpd_dim) for period in period_list]

        discs += [MRD(
            in_channels=in_channels,
            n_fft=n_fft,
            band_ratios=band_ratios,
            dim=mrd_dim,
        ) for n_fft in n_fft_list]

        self.layers = nn.ModuleList(discs)

    def preprocess(self, x: Tensor):
        x = x - x.mean(dim=-1, keepdim=True)
        x = x / (x.abs().max(dim=-1, keepdim=True)[0] + 1e-8)
        return 0.8 * x

    def forward(self, x: Tensor) -> List[List[Tensor]]:
        x = self.preprocess(x)
        return [layer(x) for layer in self.layers]


class GANLoss(Discriminator, GANMixin):
    def __init__(
        self,
        msd_dim: int = 16,
        mpd_dim: int = 32,
        mrd_dim: int = 32,
        *args,
        gan_type: GanType = GanType.Hinge,
        gradient_penalty: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(msd_dim=msd_dim, mpd_dim=mpd_dim, mrd_dim=mrd_dim, *args, **kwargs)

        self.set_gan(gan_type, gradient_penalty=gradient_penalty)

    def _compute_all_logits(self, x):
        return super().forward(x)

    def forward(self, x):
        fmaps = self._compute_all_logits(x)
        return sum([self.random_weight(fmap[-1]) for fmap in fmaps])

    def discriminator_loss(self, fake: Tensor, real: Tensor):
        d_fake = self._compute_all_logits(fake.detach())
        d_real = self._compute_all_logits(real)

        loss_fake = 0
        loss_real = 0
        for fmap_fake, fmap_real in zip(d_fake, d_real):
            loss_fake += self.fake_loss(fmap_fake[-1])
            loss_real += self.real_loss(fmap_real[-1])

        gradient_penalty = self.compute_gradient_penalty(real, fake)
        lambda_gp = self.gradient_penalty

        loss = loss_real + loss_fake + lambda_gp * gradient_penalty
        return loss, {"real": loss_real, "fake": loss_fake, "gp": gradient_penalty}

    def generator_loss(self, fake, real):
        d_fake = self._compute_all_logits(fake)
        d_real = self._compute_all_logits(real)

        loss_adv = 0

        for x_fake in d_fake:
            loss_adv += self.adv_loss(x_fake[-1])

        loss_feature = 0

        for i in range(len(d_fake)):
            for j in range(len(d_fake[i]) - 1):
                loss_feature += self.feature_loss(d_fake[i][j], d_real[i][j].detach())

        loss = loss_adv + loss_feature
        loss_dict = {"adv": loss_adv, "feature": loss_feature}
        return loss, loss_dict
# EOF