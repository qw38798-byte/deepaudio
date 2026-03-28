from pathlib import Path
from tqdm import tqdm

from pathlib import Path

from deepaudio.datasets.test import DAC
from deepaudio.datasets.types import DatasetName
from deepaudio.wrapper import utils

from ..module import CodecWrapper


@CodecWrapper.register(DatasetName.DAC)
def eval_dac(
    self: CodecWrapper,
    save_dir: Path = None,
    num_saves: int = 4,
    **ola_kwds
):
    if save_dir is None:
        save_dir = f"assets/{self.__class__.__name__}"

    save_dir = Path(save_dir) / "DAC"

    save_dir.mkdir(parents=True, exist_ok=True)

    dataset = DAC()
    metrics_dict = {
        subset: []
    for subset in dataset.subsets
    }

    for i, waveforms in tqdm(enumerate(dataset), total=len(dataset)):
        waveforms = waveforms.to(self.device) # (s, c, t)
        for s, subset in enumerate(dataset.subsets):
            raw = waveforms[s]
            fake = self.reconstruct(raw, **ola_kwds) # (c, t)
            metrics = self.evaluator(fake, raw)
            metrics_dict[subset].append(metrics)

            if num_saves > 0:
                self.save_waveforms(
                    named_waveforms={
                        f"{subset}_{i}_raw": raw,
                        f"{subset}_{i}_rec": fake,
                    },
                    save_dir=save_dir,
                    sample_rate=dataset.sample_rate
                )
                num_saves -= 1

    for subset in dataset.subsets:
        metrics = utils.metric.save_metrics(
            utils.metric.collate_metric_list(metrics_dict[subset]),
            file_path=save_dir / f"{subset}.csv",
        )
    return metrics_dict
