import seaborn as sns
from matplotlib import pyplot as plt

import torch
from torch import Tensor

from .module import HyperConnection


def _prod_A_r(
    *hyper_connections: HyperConnection,
    t: int,
    k: int,
):
    A = torch.eye(hyper_connections[0].A_r.shape[0], device=hyper_connections[0].A_r.device)
    for i in range(t, k+1):
        A = A @ hyper_connections[i].A_r
    return A


@torch.inference_mode()
def get_conection_matrix_0(
    *hyper_connections: HyperConnection,
) -> Tensor:
    """
    Get connection matrix from list of hyper connections.

    Args:
        hyper_connections: List of hyper connections.

    Returns:
        Connection matrix of shape (k, k).
    """
    C = torch.zeros((len(hyper_connections),  len(hyper_connections)))
    for k in range(1, len(hyper_connections)): # input of k-th layer
        for j in range(k): # output of j-th layer
            C[k, j] = hyper_connections[j].B \
                @ _prod_A_r(*hyper_connections, t=j+1, k=k-1) \
                @ hyper_connections[k].A_m
    return C


@torch.inference_mode()
def get_connection_matrix_i(
    *hyper_connections: HyperConnection,
) -> Tensor:
    C_list = torch.zeros(
        hyper_connections[0].expansion_rate,
        len(hyper_connections),
        len(hyper_connections)
    )
    for k in range(1, len(hyper_connections)):
        for j in range(k):
            C_list[:, k, j] = _prod_A_r(*hyper_connections, t=j+1, k=k) @ hyper_connections[j].B# .T
    return C_list


def plot_connection_matrix(
    *hyper_connections: HyperConnection,
):
    C_0 = get_conection_matrix_0(*hyper_connections)
    C_list = get_connection_matrix_i(*hyper_connections)

    width = 4

    fig, axes = plt.subplots(
        1, (1 + len(C_list)),
        figsize=((2 + len(C_list)) * width, width)
    )

    sns.heatmap(C_0, ax=axes[0])
    for i in range(len(C_list)):
        sns.heatmap(C_list[i], ax=axes[i+1])

    return fig
# EOF