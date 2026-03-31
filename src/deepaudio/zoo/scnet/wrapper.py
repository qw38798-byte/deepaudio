import torch
import torch.nn as nn

from torch import Tensor
from .model import SCNet as _SCNet


class SCNet(nn.Module):
    """
    Profile:
    ```
    SCNet:51.50 M
    └── model.SCNet:51.50 M
    │   └── encoder.ModuleList:2.52 M
    │   ├── decoder.ModuleList:3.88 M
    │   ├── separation_net.SeparationNet:45.11 M
    ```

    Usage Example:
    =========================
    Reported:

    bass: 9.23,
    drums: 11.51
    vocals: 11.05
    other: 7.41

    >>> from deepaudio.pretrained.separator.scnet import SCNet
    >>> model = SCNet().cuda()
    >>> sdr = model.eval_musdb(
    ... "assets",
    ... chunk_size = 10,
    ... nosie_scale = 0.
    ... ) # ["bass", "drums", "other", "vocals"]
    tensor([ 8.8109, 11.1462,  7.1417, 10.8395], device='cuda:0')

    ... window = None
    tensor([ 8.8688, 11.2043,  7.2011, 10.8473], device='cuda:0')

    ... window = None & window_size = 11 * 44100
    tensor([ 9.1616, 11.5610,  7.3786, 11.0012], device='cuda:0')

    ... nosie_scale = 1.
    tensor([  2.0351, -20.6936, -17.2562,  -0.0644], device='cuda:0')

    ... noise_scale = 0.5
    tensor([  2.4957,   4.0401, -15.7661,   2.1114], device='cuda:0')

    >>> model.eval_rawstems("assets/scnet/rawstems")
    1000it [03:52,  4.29it/s]
    Bass -> Mean SDR: 4.293055534362793, Median SDR: 2.9975733757019043
    1000it [03:59,  4.17it/s]
    Rhy -> Mean SDR: 3.533647298812866, Median SDR: 2.5122146606445312
    1000it [04:05,  4.08it/s]
    Voc -> Mean SDR: 4.432349681854248, Median SDR: 2.6326980590820312
    """
    model_path: str = "/mnt/pami14/zhuyin/pretrained/scnet/model_scnet_ep_54_sdr_9.8051.ckpt"
    num_channels: int = 2
    sample_rate: int = 44100
    def __init__(
        self,
        model_path: str = None,
    ):
        super().__init__()

        if model_path is None:
            model_path = self.model_path
        self.model_path = model_path

        self._model = _SCNet(
            dims=[4, 64, 128, 256],
            band_SR=[0.230, 0.370, 0.400],
            num_dplayer=8,
        )
        self.use_condition = False

        try:
            state_dict = torch.load(f=self.model_path, weights_only=True)
            self._model.load_state_dict(state_dict)
        except Exception as e:
            print(e)

    def forward(self, mixture: Tensor):
        # print(mixture.shape)
        if mixture.ndim == 2:
            mixture = mixture[None, ...]
            stacked_waveforms = self._model(mixture)
            stacked_waveforms = stacked_waveforms.squeeze(0)
        else:
            stacked_waveforms = self._model(mixture)
        # print(stacked_waveforms.shape)
        named_waveforms = {}
        for i, label in enumerate(self._model.sources):
            named_waveforms[label] = stacked_waveforms[:, i]
        return named_waveforms

    @property
    def sources(self):
        return self._model.sources

    # @torch.inference_mode()
    # def eval_rawstems(
    #     self,
    #     save_dir: str,
    #     dataset_dir: str = "/mnt/pami14/zhuyin/dataset",
    # ):
    #     # model: ['drums', 'bass', 'other', 'vocals']
    #     # raw_stems:
    #     origin_label_list = ['Bass', 'Rhy', 'Voc'] # bass, drums, vocals

    #     label_to_id = {
    #         'Bass': 1,
    #         'Rhy': 0,
    #         'Voc': -1
    #     }
    #     #
    #     num_save_tracks = 1

    #     for label in origin_label_list:
    #         # print(label)

    #         dataset = RawStemsTest(dataset_dir, stem=label)
    #         sdr_list = []

    #         for i, (mixture, target) in tqdm(enumerate(dataset), total=len(dataset)):
    #             x = mixture[None, ...].to(self.device) # (1, c, t)
    #             preds = self.separate(x) # (1, s, c, t)
    #             # print(label)
    #             est = preds.squeeze(dim=0)[label_to_id[label]] # (c, t)
    #             sdr = self.global_sdr(est, target.to(self.device))
    #             sdr_list.append(sdr.item())

    #             if i < num_save_tracks:
    #                 wk = Path(f"{save_dir}/{label}_{i}")
    #                 wk.mkdir(parents=True, exist_ok=True)

    #                 torchaudio.save_with_torchcodec(
    #                     f"{wk}/mixture.mp3",
    #                     mixture,
    #                     sample_rate=self.sample_rate
    #                 )

    #                 torchaudio.save_with_torchcodec(
    #                     f"{wk}/target.mp3",
    #                     target,
    #                     sample_rate=self.sample_rate
    #                 )

    #                 wk = wk / 'ests'
    #                 wk.mkdir(exist_ok=True)

    #                 for k, target in enumerate(self.label_list):
    #                     torchaudio.save_with_torchcodec(
    #                         f"{wk}/{target}.mp3",
    #                         preds[0, k].cpu(),
    #                         sample_rate=self.sample_rate
    #                     )

    #         sdrs = torch.tensor(sdr_list)
    #         print(f"{label} -> Mean SDR: {sdrs.mean()}, Median SDR: {sdrs.median()}")
# EOF
