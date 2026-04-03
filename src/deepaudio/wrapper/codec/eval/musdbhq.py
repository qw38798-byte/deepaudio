from pathlib import Path

from torch import Tensor
from torchaudio.datasets import MUSDB_HQ
from tqdm import tqdm

from deepaudio.protocol.dataset import DatasetName
from deepaudio.environ import MUSDBHQ_DATASET_DIR
from deepaudio.wrapper import utils

from ..module import CodecWrapper


@CodecWrapper.register(DatasetName.MUSDB_HQ)
def eval_musdbhq(
    self: CodecWrapper,
    save_dir: Path = None,
    dataset_dir: str = MUSDBHQ_DATASET_DIR,
    num_saves: int = 4,
    **ola_kwds
):
    if save_dir is None:
        save_dir = "codec_assets/musdbhq"

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    source_list = ["bass", "drums", "other", "vocals"]
    test_db = MUSDB_HQ(dataset_dir, sources=source_list, subset="test")

    metrics = {
        source: [] for source in source_list
    }

    metrics["mixture"] = []

    row_names = []

    # with tqdm(test_db) as pbar:
    for track in tqdm(test_db):
        sources, sr, num_frames, name = track
        row_names.append(name)

        sources: Tensor = sources.to(self.device)

        # sr should be 44100
        for i, label in enumerate(source_list):
            raw: Tensor = sources[i]
            # num_channels, num_frames
            raw = self.preprocess_waveform(raw, sr)

            fake = self.reconstruct(
                raw,
                verbose=False,
                **ola_kwds
            )

            if num_saves > 0:
                self.save_waveforms(
                    named_waveforms={
                        f"{name}/{label}_raw": raw,
                        f"{name}/{label}_rec": fake,
                    },
                    save_dir=save_dir,
                    sample_rate=self.sample_rate
                )
                num_saves -= 1

            metric = self.evaluator.forward(fake, raw)

            metrics[label].append(metric)

        raw = sources.sum(dim=0)
        fake = self.reconstruct(raw, verbose=False, **ola_kwds)

        metric = self.evaluator.forward(fake, raw)

        metrics["mixture"].append(metric)

    for label in source_list + ["mixture"]:
        utils.metric.save_metrics(
            utils.metric.collate_metric_list(metrics[label]),
            file_path=save_dir / f"{label}.csv",
            handler=self.io_handler,
            row_names=row_names
        )
    return metrics
# EOF