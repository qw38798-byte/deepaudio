from typing import Literal

import torch
import matplotlib.pyplot as plt
from torch import nn, Tensor
from torch.utils.data import Dataset, DataLoader
from matplotlib import cm

from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.pl_module.utils import OptimizerType, OptimizerConfig
from deepaudio.framework.flow_matching import DiscreteFlowMatching


def inf_train_gen(n_grid_points: int = 128, batch_size: int = 200, device: str = "cpu") -> Tensor:
    assert n_grid_points % 4 == 0, "number of grid points has to be divisible by 4"

    n_grid_points = n_grid_points // 4

    x1 = torch.randint(low=0, high=n_grid_points * 4, size=(batch_size,), device=device)
    samples_x2 = torch.randint(low=0, high=n_grid_points, size=(batch_size,), device=device)

    x2 = (
        samples_x2
        + 2 * n_grid_points
        - torch.randint(low=0, high=2, size=(batch_size,), device=device) * 2 * n_grid_points
        + (torch.floor(x1 / n_grid_points) % 2) * n_grid_points
    )

    x_end = 1.0 * torch.cat([x1[:, None], x2[:, None]], dim=1)

    return x_end.long()


# Activation class
class Swish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(x) * x

# Activation class
class Swish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(x) * x

# Model class
class MLP(nn.Module):
    def __init__(
        self, input_dim: int = 128, time_dim: int = 1, hidden_dim=128, length=2):
        super().__init__()
        self.input_dim = input_dim
        self.time_dim = time_dim
        self.hidden_dim = hidden_dim

        self.time_embedding = nn.Linear(1, time_dim)
        self.token_embedding = torch.nn.Embedding(self.input_dim, hidden_dim)

        self.main = nn.Sequential(
            Swish(),
            nn.Linear(hidden_dim * length + time_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, self.input_dim * length),
        )

    def forward(self, x, t):
        t = self.time_embedding(t.unsqueeze(-1))
        x = self.token_embedding(x)

        B, N, d = x.shape
        x = x.reshape(B, N * d)

        h = torch.cat([x, t], dim=1)
        h = self.main(h)

        h = h.reshape(B, N, self.input_dim)

        return h


class ExampleDiscrete2d(LightningModuleAdapter):
    def __init__(
        self,
        vocab_size: int = 128,
        source_distribution: Literal["uniform", "mask"] = "uniform",
        train_batch_size: int = 4096,
        train_num_samples: int = 409_6000,
        train_num_workers: int = 8,
        **kwargs
    ):
        if source_distribution == "mask":
            vocab_size += 1
        self.vocab_size = vocab_size
        self.source_distribution = source_distribution

        self.train_batch_size = train_batch_size
        self.train_num_samples = train_num_samples
        self.train_num_workers = train_num_workers

        model_or_dict = MLP(input_dim=vocab_size)

        super().__init__(
            model_or_dict=model_or_dict,
            **kwargs
        )

        self.flow_matching = DiscreteFlowMatching(
            vocab_size=vocab_size,
            source_distribution=source_distribution,
        )

    def train_dataloader(self):
        class TrainDataset(Dataset):
            def __init__(self, num_samples: int):
                self.num_samples = num_samples

            def __len__(self):
                return self.num_samples

            def __getitem__(self, index):
                return inf_train_gen(batch_size=1, device="cpu")[0]

        return DataLoader(
            TrainDataset(self.train_num_samples),
            batch_size=self.train_batch_size,
            num_workers=self.train_num_workers,
            shuffle=False,
            drop_last=True,
        )

    def training_step(self, batch):
        x_1 = batch
        loss = self.flow_matching.compute_loss(
            self.model,
            x_1,
        )
        self.log("loss", loss, prog_bar=True)
        return loss

    def plot_outputs(
        self,
        n_cols: int = 10,
        nfe: int = 64,
    ):
        sol = self.flow_matching.sample(
            self.model,
            x_0=self.flow_matching.create_x_0(torch.randn(50_000, 2).to(self.device)),
            n_cols=n_cols,
            nfe=nfe
        ).detach().cpu()

        fig, axs = plt.subplots(1, n_cols, figsize = (20, 20))

        if self.source_distribution == "mask":
            mask_tensor = torch.tensor([self.vocab_size, self.vocab_size]).unsqueeze(0)

        linspace_to_plot = torch.linspace(0,  1 - 1e-3, n_cols)
        step_size = 1 / nfe

        for idx, step in enumerate(linspace_to_plot):
            step = int(step.item() * nfe)

            if self.source_distribution == "uniform":
                sol_step = sol[idx, ...]
            elif self.source_distribution == "mask":
                sol_step = sol[idx, ...]
                sol_step = sol_step[torch.ne(sol_step, mask_tensor).all(dim=1), ...]

                if sol_step.size == 0:
                    axs[idx].hist2d([], [], bins=10)
                    axs[idx].set_aspect('equal')
                    axs[idx].axis('off')
                    axs[idx].set_title('t= %.2f' % (step * step_size))

                    continue
            else:
                raise NotImplementedError

            H = axs[idx].hist2d(sol_step[:, 0], sol_step[:, 1], bins=self.vocab_size)

            cmin = 0.0
            cmax = torch.quantile(torch.from_numpy(H[0]), 0.95).item()

            norm = cm.colors.Normalize(vmax=cmax, vmin=cmin)

            _ = axs[idx].hist2d(sol_step[:, 0], sol_step[:, 1], bins=self.vocab_size, norm=norm)

            axs[idx].set_aspect('equal')
            axs[idx].axis('off')
            axs[idx].set_title(f't= {linspace_to_plot[idx].item():.2f}')

        plt.tight_layout()
        return fig

    @property
    def optimizer_config(self):
        if self._optimizer_config is None:
            self._optimizer_config = OptimizerConfig(
                name=OptimizerType.ADAM,
                optimizer_kwargs={"lr": 1e-3},
            )
        return self._optimizer_config
# EOF