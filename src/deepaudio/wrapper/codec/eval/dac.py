import time
from pathlib import Path
from tqdm import tqdm

from deepaudio.protocol.dataset import DatasetName
from deepaudio.datasets.test import DAC
from deepaudio.wrapper import utils

from ..module import CodecWrapper


@CodecWrapper.register(DatasetName.DAC)
def eval_on_dac(
    codec: CodecWrapper,
    save_dir: Path = None,
    num_saves: int = 4,
    **ola_kwds
):
    if save_dir is None:
        save_dir = f"assets/{codec.model.__class__.__name__}"

    save_dir = Path(save_dir) / "DAC"
    print("Saving to: ", save_dir)

    save_dir.mkdir(parents=True, exist_ok=True)

    dataset = DAC()
    metrics_dict = {
        subset: []
    for subset in dataset.subsets
    }

    orig_sr = dataset.sample_rate

    for i, waveforms in tqdm(enumerate(dataset), total=len(dataset)):
        waveforms = waveforms.to(codec.device) # (s, c, t)
        for s, subset in enumerate(dataset.subsets):
            raw = waveforms[s] # (c, t)
            raw = codec.preprocess_waveform(raw, orig_sr)
            start_time = time.perf_counter()
            fake = codec.reconstruct(raw, **ola_kwds) # (c, t)
            elapsed_time = time.perf_counter() - start_time
            duration_seconds = raw.size(-1) / float(codec.sample_rate)
            rtf = elapsed_time / max(duration_seconds, 1e-12)
            metrics = codec.evaluator(fake, raw)
            metrics["rtf"] = raw.new_tensor(rtf)
            metrics_dict[subset].append(metrics)

            if num_saves > 0:
                codec.save_waveforms(
                    named_waveforms={
                        f"{subset}_{i}_raw": raw,
                        f"{subset}_{i}_rec": fake,
                    },
                    save_dir=save_dir,
                    sample_rate=codec.sample_rate
                )
                num_saves -= 1

    for subset in dataset.subsets:
        print("Saving metrics to: ", save_dir / f"{subset}.csv")
        metrics = utils.metric.save_metrics(
            utils.metric.collate_metric_list(metrics_dict[subset]),
            file_path=save_dir / f"{subset}.csv",
        )
    return metrics_dict
