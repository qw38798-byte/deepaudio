from typing import Literal

import torch
import matplotlib.pyplot as plt
from torch import nn, Tensor
from torch.utils.data import Dataset, DataLoader
from matplotlib import cm

from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.framework.flow_matching import ContinuousFlowMatching


def inf_train_gen(batch_size: int = 200, device: str = "cpu"):
    x1 = torch.rand(batch_size, device=device) * 4 - 2
    x2_ = torch.rand(batch_size, device=device) - torch.randint(high=2, size=(batch_size, ), device=device) * 2
    x2 = x2_ + (torch.floor(x1) % 2)
    data = 1.0 * torch.cat([x1[:, None], x2[:, None]], dim=1) / 0.45
    return data.float()


# Activation class
class Swish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(x) * x

# Model class
class MLP(nn.Module):
    def __init__(self, input_dim: int = 2, time_dim: int = 1, hidden_dim: int = 128):
        super().__init__()

        self.input_dim = input_dim
        self.time_dim = time_dim
        self.hidden_dim = hidden_dim

        self.main = nn.Sequential(
            nn.Linear(input_dim+time_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, input_dim),
            )

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        sz = x.size()
        x = x.reshape(-1, self.input_dim)
        t = t.reshape(-1, self.time_dim).float()

        t = t.reshape(-1, 1).expand(x.shape[0], 1)
        h = torch.cat([x, t], dim=1)
        output = self.main(h)

        return output.reshape(*sz)


class Example2D(LightningModuleAdapter):
    def __init__(
        self,
        source_distribution: Literal["uniform", "gaussian"] = "uniform",
        train_batch_size: int = 200,
        train_num_samples: int = 200_000,
        train_num_workers: int = 0,
        **kwargs
    ):
        model_or_dict = MLP(),
        super().__init__(model_or_dict=model_or_dict, **kwargs)
        self.train_batch_size = train_batch_size
        self.train_num_samples = train_num_samples
        self.train_num_workers = train_num_workers

        self.flow_matching = ContinuousFlowMatching(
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

    def plot_outputs(self):
        sol = self.flow_matching.sample(
            self.model,
            x_0=self.flow_matching.create_x_0(torch.randn(50_000, 2).to(self.device)),
        )
        T = torch.linspace(0, 1, 10).to(self.device)

        fig, axs = plt.subplots(1, 10,figsize=(20,20))

        for i in range(10):
            H= axs[i].hist2d(sol[i,:,0], sol[i,:,1], 300, range=((-5,5), (-5,5)))

            cmin = 0.0
            cmax = torch.quantile(torch.from_numpy(H[0]), 0.99).item()

            norm = cm.colors.Normalize(vmax=cmax, vmin=cmin)

            _ = axs[i].hist2d(sol[i,:,0], sol[i,:,1], 300, range=((-5,5), (-5,5)), norm=norm)

            axs[i].set_aspect('equal')
            axs[i].axis('off')
            axs[i].set_title('t= %.2f' % (T[i]))

        plt.tight_layout()
        plt.show()