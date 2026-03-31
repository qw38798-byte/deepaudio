import torch
import matplotlib.pyplot as plt

from typing import Literal
from torch import distributions as D, Size


class DistributionPlotter:
    def __init__(
        self,
        distribution: D.Distribution | D.MixtureSameFamily =None,
        num_samples: int = 1000,
    ):
        self.distribution = distribution
        self._is_mixture = False

        if isinstance(distribution, D.MixtureSameFamily):
            self.mixture_distribution = self.distribution.mixture_distribution
            self.component_distribution = self.distribution.component_distribution
            self._is_mixture = True

        assert self.distribution.batch_shape == torch.Size([]), f"Can only discretize univariate distributions"

        self.num_samples = num_samples
        self._data = None
        self._component_indices = None
        self.reset()

    @property
    def is_mixture(self):
        return self._is_mixture

    def reset(self):
        if self.is_mixture:
            self._data, self._component_indices = _sample_from_mixture(
                mixture_distribution=self.distribution.mixture_distribution,
                component_distribution=self.distribution.component_distribution,
                sample_shape=self.num_samples
            )
        else:
            self._data = self.distribution.sample((self.num_samples,))
            self._component_indices = None

    @property
    def data(self):
        return self._data

    @property
    def ndarray(self):
        return self.data.cpu().numpy()

    @property
    def component_indices(self):
        if self._component_indices is None:
            raise ValueError("component_indices are only available for mixture distributions.")
        return self._component_indices.cpu().numpy()

    def _fit_transform(
        self,
        decomposition: Literal["pca", "t-sne"] = "pca",
        *args, **kwargs
    ):
        nparray = self.data.flatten(start_dim=1).cpu().numpy()
        if decomposition == "pca":
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2, *args, **kwargs)
            return pca.fit_transform(nparray)
        elif decomposition == "t-sne":
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2, *args, **kwargs)
            return tsne.fit_transform(nparray)

    def plot(
        self,
        decomposition: Literal["pca", "t-sne"] = "pca",
        *args, **kwargs
    ):
        if len(self._data.shape) == 2 and self._data.size(-1) == 2:
            points = self.ndarray
        else:
            points = self._fit_transform(decomposition, *args, **kwargs)

        if self._is_mixture:
            cmap = plt.get_cmap("tab20")
            scatter = plt.scatter(
                points[:, 0], points[:, 1],
                c=self.component_indices,
                cmap=cmap,
                s=1,
                alpha=0.7
            )
            cbar = plt.colorbar(scatter)
            cbar.set_ticks(range(len(self.distribution.mixture_distribution.probs)))
            cbar.set_ticklabels([f"{i}" for i in range(len(self.distribution.mixture_distribution.probs))])
        else:
            plt.scatter(points[:, 0], points[:, 1], s=1, color='blue', alpha=0.7)


def _sample_from_mixture(
    mixture_distribution: D.Distribution,
    component_distribution: D.Distribution,
    sample_shape: Size | int,
):
    batch_shape = component_distribution.batch_shape[:-1]

    gather_dim = 1 + len(batch_shape)

    if isinstance(sample_shape, int):
        sample_shape = (sample_shape,)

    # (n, B)
    mix_sample = mixture_distribution.sample(sample_shape)
    mix_shape = mix_sample.shape

    # (n, B, k, event_shape)
    comp_samples = component_distribution.sample(sample_shape)

    # (n, B, 1, ..., 1)
    mix_sample_r = mix_sample.view(
        mix_shape + torch.Size([1] * (len(component_distribution.event_shape) + 1))
    )

    mix_sample_r = mix_sample_r.repeat(
        torch.Size([1] * len(mix_shape)) + torch.Size([1]) + component_distribution.event_shape)
    samples = torch.gather(comp_samples, gather_dim, mix_sample_r).squeeze(gather_dim)

    indices = mix_sample

    return samples, indices
# EOF