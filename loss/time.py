import torch
from torch import nn, Tensor
from einops import reduce


def global_sdr(est: Tensor, ref: Tensor, eps=1e-8):
    """
    The global SDR is a basic SNR (no distortion filter, no framewise computation), as in MDX21/23 challenges.
    It's also called "new SDR" (nSDR) in DEMUCS or "utterance SDR" (uSDR) in BSRNN.

    Args:
        est (Tensor): [..., n_channels, n_samples]

        ref (Tensor): [..., n_channels, n_samples]

    Returns:
        output (Tensor): [...]
    """
    dif = est - ref
    num = reduce(ref.square(), "... c t -> ...", "sum") + eps
    den = reduce(dif.square(), "... c t -> ...", "sum") + eps
    sdr = 10 * torch.log10(num / den)
    return sdr


def si_target(
    est: Tensor,
    ref: Tensor,
    eps: float = 1e-8,
    min_energy: float = 1e-12,
    fallback: float = 1.0
):
    """
    Scale-Invariant target computation with protection against zero inputs.

    Args:
        est (Tensor): Estimated signal tensor
        ref (Tensor): Reference signal tensor
        eps (float): Numerical stability epsilon
        min_energy (float): Minimum energy threshold for valid signals
        fallback (float): Alpha value to use when est energy is too low

    Returns:
        Scaled reference signal that best matches the estimate
    """
    ref_energy = reduce(ref * ref, "... c t -> ...", "sum")
    est_energy = reduce(est * est, "... c t -> ...", "sum")

    num = reduce(est * ref, "... c t -> ...", "sum")

    alpha_default = torch.full_like(num, fallback)

    alpha_normal = num / (ref_energy + eps)

    alpha = torch.where(est_energy < min_energy, alpha_default, alpha_normal)

    return alpha[..., None, None] * ref


def si_snr(est: Tensor, ref: Tensor, eps=1e-8):
    """
    Scale-invariant SNR (SI-SNR). The SI-SNR is a measure of the difference between two signals.
    The difference is computed as the mean squared error between the two signals, normalized by the
    energy of the reference signal. The normalization is done by dividing the MSE by the energy of the
    reference signal.

    Args:
        ref (Tensor): [..., n_channels, n_samples]

        est (Tensor): [..., n_channels, n_samples]

    Returns:
        output (Tensor): [...]
    """
    target = si_target(est, ref, eps)
    return global_sdr(est, target, eps)


class SDRLoss(nn.Module):
    """Signal-to-Distortion Ratio loss.

    Negative SDR or SI-SNR for minimization.

    Args:
        scale_invariant: Use SI-SNR. Default: True.
        eps: Numerical stability. Default: 1e-8.
    """
    def __init__(
        self,
        scale_invariant: bool = True,
        eps: float = 1e-8
    ):
        super().__init__()
        self.scale_invariant = scale_invariant
        self.eps = eps
        # Choose loss function
        self.loss_fn = si_snr if self.scale_invariant else global_sdr

    def forward(self, input: Tensor, target: Tensor):
        """
        Args:
            input: (B, C, T) estimated audio.
            target: (B, C, T) target audio.

        Returns:
            Negative mean SDR/SI-SNR.
        """
        # Compute SDRs and return negative mean
        sdrs = self.loss_fn(input, target, self.eps)
        return -sdrs.mean()
# EOF