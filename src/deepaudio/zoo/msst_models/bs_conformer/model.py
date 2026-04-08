from pathlib import Path

from .._msst_base import ZooModelBackend


class BSConformerModel(ZooModelBackend):
    def __init__(self, model_path=None, config_path=None, device='cpu'):
        cfg = config_path or str(Path(__file__).with_name('config_bs_conformer.yaml'))
        super().__init__(
            model_type='bs_conformer',
            config_path=cfg,
            model_path=model_path,
            device=device,
        )
