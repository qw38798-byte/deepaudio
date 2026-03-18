from typing import List
from pathlib import Path


import pandas as pd
import seaborn as sns


def plot_csv_files(
    root: Path = None,
    csv_files: List[Path] = None,
    loc_list: List[str] = None
):
    if root:
        csv_files = Path(root).iterdir()
    else:
        assert csv_files is not None
        csv_files = [Path(file) for file in csv_files]

    all_dfs = []

    csv_files = sorted([file for file in csv_files if not file.is_dir()])

    for file in csv_files:
        file: Path
        df = pd.read_csv(file)
        df["source"] = file.stem
        all_dfs.append(df)

    combined_df = pd.concat(all_dfs).rename(columns={"Unnamed: 0": "step"})

    melted_df = combined_df.melt(
        id_vars=["step", "source"],
        value_vars=combined_df.columns[1:-1],
        var_name="metric", value_name="value"
    )

    g = sns.FacetGrid(
        melted_df,
        col="metric",
        hue="source",
        sharey=False
    )

    g.map(sns.lineplot, "step", "value", linewidth=2.5)

    g.set_axis_labels("", "")
    g.set_titles("{col_name}")

    if loc_list is None:
        loc_list = ["upper right"] * len(g.axes.flat)

    for i, ax in enumerate(g.axes.flat):
        ax.legend(loc=loc_list[i], frameon=True, fancybox=True, shadow=True)
