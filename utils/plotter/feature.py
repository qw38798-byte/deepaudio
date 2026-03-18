from typing import Optional

import seaborn as sns
import matplotlib.pyplot as plt

from torch import Tensor
from sklearn.manifold import TSNE


def plot_feature(
    feature: Tensor,
    label: Optional[Tensor] = None,
    *,
    random_state: int = 42,
    palette: str = 'bright',
    **kwargs
):
    feature = feature.flatten(1) # (batch_size, num_features)
    feature = feature.detach().cpu().numpy()

    if feature.shape[-1] > 2:
        tsne = TSNE(random_state=random_state)
        feature = tsne.fit_transform(feature)

    if label is not None:
        kwargs["hue"] = label.detach().cpu().numpy()

    ax = sns.scatterplot(
        x=feature[:, 0],
        y=feature[:, 1],
        palette=palette,
        **kwargs
    )

    plt.legend(title="")

    return ax
# EOF