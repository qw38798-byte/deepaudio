from typing import List, Literal, Tuple, Dict

import torch
from torch import Tensor
from torch.nn import functional as F
from einops import rearrange


def calculate_rms(y: Tensor, dim=-1, keepdim=True) -> Tensor:
    """
    Calculate the Root-Mean-Square (RMS) of a tensor along a specified dimension.

    This function computes the RMS value by first squaring the input tensor,
    calculating the mean of the squared values along the specified dimension,
    and then taking the square root of that mean.

    Args:
        y (Tensor):
            Input tensor of any shape.
        dim (int, optional):
            The dimension along which to compute the RMS. Default is -1 (last dimension).
        keepdim (bool, optional):
            If True, the output tensor will have the same number of dimensions as the input tensor,
            with the specified dimension set to 1. If False, the specified dimension will be squeezed out.
            Default is True.

    Returns:
        Tensor:
            A tensor with the same shape as `y`, except for the dimension specified by `dim`,
            which will be 1 if `keepdim` is True, otherwise it will be removed.
    """
    y_squared = torch.pow(y, 2)  # need to square signal before mean and sqrt
    y_mean = torch.mean(y_squared, dim=dim, keepdim=keepdim)
    y_rms = torch.sqrt(y_mean)
    return y_rms


class SourceActivityDetector:
    """
    Source Activity Detector (SAD)

    largely adpated from: https://github.com/amanteur/BandSplitRNN-Pytorch/blob/main/src/data/preprocessing.py

    This class implements a detector for salient audio segments in a given signal.
    It processes the audio signal by dividing it into overlapping windows, calculating
    the Root-Mean-Square (RMS) for each segment, and applying thresholds to identify
    segments that contain significant audio activity.
    """
    def __init__(
        self,
        sample_rate: int,
        duration: float,
        overlap_ratio: float = 0.5,
        n_chunks_per_segment: int = 10,
        gamma: float = 1e-3,
        threshold_max_quantile: float = 0.15,
        threshold_segment: float = 0.5,
        eps: float = 1e-5,
    ):
        """
        Initialize the SourceActivityDetector.

        Args:
            sample_rate (int):
                Sampling rate of the audio signal.
            duration (float):
                Duration of the audio segments in seconds.
            overlap_ratio (float, optional):
                The ratio of overlap between successive windows. Defaults to 0.5.
            n_chunks_per_segment (int, optional):
                The number of chunks per audio segment. Defaults to 10.
            gamma (float, optional):
                A small positive value used to avoid division by zero when computing the RMS.
                Defaults to 1e-3.
            threshold_max_quantile (float, optional):
                The maximum quantile of the RMS values to be considered as the threshold for
                detecting salient segments. Defaults to 0.15.
            threshold_segment (float, optional):
                The minimum RMS value required for a segment to be considered as salient.
                Defaults to 0.5.
            eps (float, optional):
                A small positive value used to avoid division by zero when computing the RMS.
                Defaults to 1e-5.
        """
        self.n_chunks_per_segment = n_chunks_per_segment
        self.eps = eps
        self.gamma = gamma
        self.threshold_max_quantile = threshold_max_quantile
        self.threshold_segment = threshold_segment

        self.sample_rate = sample_rate
        self.n_chunks_per_segment = n_chunks_per_segment
        self.eps = eps
        self.gamma = gamma
        self.threshold_max_quantile = threshold_max_quantile
        self.threshold_segment = threshold_segment

        self.window_size = int(sample_rate * duration)
        self.step_size = int(self.window_size * (1 - overlap_ratio))

    def unfold_and_chunk(self, x: Tensor) -> Tensor:
        """
        Unfolds the input tensor into windows and splits each window into chunks.

        Workflow:

        - Unfold the tensor `y` by `window_size` and `hop_size`.
            Resulting shape: (num_channels, num_windows, window_size)
            where num_windows = (num_samples - window_size) / hop_size + 1.

        - Split each window into `n_chunks_per_segment` chunks.
            Resulting shape: (num_channels, num_windows, n_chunks_per_segment, chunk_size).

        Args:
            y (Tensor): (num_channels, num_samples)

        Returns:
            _ (Tensor): (num_channels, num_windows, n_chunks_per_segment, chunk_size).
        """
        if x.size(-1) < self.window_size:
            pad = self.window_size - x.size(-1)
            x = F.pad(x, (0, pad))
        x = x.unfold(-1, self.window_size, self.step_size)
        # (..., num_windows, window_size) where num_windows = (num_frames - window_size) / hop_size + 1
        x = x.chunk(self.n_chunks_per_segment, dim=-1)
        x = torch.stack(x, dim=-2) # (num_channels, num_windows, n_chunks_per_segment, chunk_size)
        return x

    def calculate_thresholds(self, rms: Tensor) -> Tensor:
        """
        Calculate thresholds for RMS values to determine active segments.

        Workflow:
        - Computes the `rms_threshold` using the specified quantile from the RMS values.

        - Calculates the percentage of active chunks for each window.

        - Masks windows where the percentage of active chunks is below a defined threshold.

        Args:
            rms (Tensor): (num_channels, num_windows, n_chunks_per_segment, 1)
            the root mean square (RMS) values across multiple channels and windows.

        Returns:
            mask (Tensor): (num_windows)
            A boolean tensor indicating which windows are active based on the calculated thresholds.
        """
        rms[rms == 0.] = self.eps

        rms_threshold = torch.quantile(
            rms,
            self.threshold_max_quantile,
            dim=-2,
            keepdim=True,
        )
        rms_threshold[rms_threshold < self.gamma] = self.gamma

        rms_percentage = torch.mean(
            (rms > rms_threshold).float(),
            dim=-2,
            keepdim=True,
        )
        rms_mask = torch.all(rms_percentage > self.threshold_segment, dim=0).squeeze(-1, -2)
        return rms_mask

    def __call__(self, y: Tensor):
        y = self.unfold_and_chunk(y)
        rms = calculate_rms(y)
        segment_saliency_mask = self.calculate_thresholds(rms)
        y_salient = y[:, segment_saliency_mask]
        y_salient = rearrange(y_salient, "c n k w -> c n (k w)")
        return y_salient, segment_saliency_mask

    def calculate_salient_indices(self, y: Tensor) -> List[int]:
        y = self.unfold_and_chunk(y)
        rms = calculate_rms(y)
        mask = self.calculate_thresholds(rms)
        # (nnum_windows)
        indices = torch.arange(mask.shape[-1])[mask] * self.step_size
        return indices.tolist()


class SilentDetector:
    _METRIC = ["peak", "db"]
    def __init__(self, num_segments: int = 5):
        self.db_ref: float = 1.
        self.num_segemnts: int = num_segments
        self.max_silent_segemnt_ratio: float = 0.1
        self.threshold: Literal["peak", "db"] = {
            "peak": 0.1,
            "db": -40,
        }

    def __call__(self, waveform: Tensor):
        assert waveform.ndim == 2
        segment_len = waveform.size(-1) // self.num_segemnts
        segments = waveform.unfold(-1, segment_len, step=segment_len) # C N T
        return self._detect_segment(segments)

    def _detect_segment(self, waveform: Tensor) -> Tuple[bool, Dict[Literal["peak", "db"], float]]:
        peak_is_low, peak = self._detect_peak(waveform)
        db_is_low, db = self._detect_db(waveform)
        is_silent = peak_is_low or db_is_low
        metric = {
            "peak": peak,
            "db": db,
        }
        return is_silent, metric

    def _detect_peak(self, waveform: Tensor):
        peak = waveform.abs().amax(dim=-1)
        peak_is_low = (peak < self.threshold["peak"]).float().mean() >= self.max_silent_segemnt_ratio
        peak = peak.min()
        return peak_is_low, peak

    def _detect_db(self, waveform: Tensor):
        rms = calculate_rms(waveform, dim=-1, keepdim=False)
        db = 20 * torch.log10(rms / self.db_ref + 1e-8)
        db_is_low = (db < self.threshold["db"]).float().mean() >= self.max_silent_segemnt_ratio
        db = db.min()
        return db_is_low, db
# EOF