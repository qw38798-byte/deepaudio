from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torchaudio.datasets import MUSDB_HQ
from tqdm import tqdm

from deepaudio.environ import MUSDBHQ_DATASET_DIR
from deepaudio.wrapper import utils
from deepaudio.protocol.dataset import DatasetName

from ..module import SeparatorWrapper


@SeparatorWrapper.register(DatasetName.MUSDB_HQ)
def eval(
    self: SeparatorWrapper,
    save_dir: Path = None,
    dataset_dir: str = MUSDBHQ_DATASET_DIR,
    num_saves: int = 1,
    **ola_kwds
):
    if save_dir is None:
        save_dir = "assets/musdb_hq"

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    SOURCES = ["bass", "drums", "other", "vocals"]
    test_db = MUSDB_HQ(dataset_dir, sources=SOURCES, subset="test")

    metrics = {
        source: [] for source in SOURCES
    }
    rtf_list = []

    row_names = []

    for track in tqdm(test_db):
        sources, sr, num_frames, name = track
        row_names.append(name)

        sources: Tensor = sources.to(self.device) # (num_sources, num_channels, num_frames)
        mixture = sources.sum(dim=0) # (num_channels, num_frames)

        start_time = perf_counter()
        named_waveforms = self.separate(
            mixture,
            verbose=False,
            **ola_kwds
        )
        elapsed = perf_counter() - start_time
        duration = num_frames / sr
        rtf_list.append(elapsed / duration)

        for i, source_name in enumerate(SOURCES):
            predicted = named_waveforms[source_name]
            metric = self.evaluator.forward(predicted, sources[i])
            metrics[source_name].append(metric)

        if num_saves > 0:
            self.save_waveforms(
                named_waveforms,
                save_dir / name,
                sample_rate=sr
            )
            num_saves -= 1

    for label in SOURCES:
        utils.metric.save_metrics(
            utils.metric.collate_metric_list(metrics[label]),
            file_path=save_dir / f"{label}.csv",
            handler=self.io_handler,
            row_names=row_names
        )

    self.io_handler.save_csv(
        save_dir / "rtf.csv",
        torch.tensor(rtf_list).unsqueeze(1),
        row_names=row_names,
        column_names=["rtf"],
    )

    metrics["rtf"] = rtf_list
    return metrics
# EOF
