from typing import Callable

import torch
from torch import Tensor
from tqdm import tqdm
from einops import rearrange


WindowOutput = Tensor | dict[str, Tensor]


def _stack_window_outputs(outputs: list[WindowOutput]) -> WindowOutput:
    first_output = outputs[0]
    if isinstance(first_output, Tensor):
        return torch.stack(outputs)

    return {
        key: torch.stack([output[key] for output in outputs])
        for key in first_output
    }


def _overlap_add_tensor_output(
    est_windows: Tensor,
    *,
    waveform: Tensor,
    step: int,
    device: torch.device,
) -> Tensor:
    output_shape = (est_windows.size(1), waveform.size(-1))
    est = torch.zeros(*output_shape, device=device)
    window_count = torch.zeros(waveform.size(-1), device=device)
    actual_window_size = est_windows.size(-1)

    for i in range(est_windows.size(0)):
        start = i * step
        end = start + actual_window_size
        est[:, start:end] += est_windows[i]
        window_count[start:end] += 1

    window_count = window_count.clamp(min=1)
    return est / window_count


def _overlap_add_output(
    est_windows: WindowOutput,
    *,
    waveform: Tensor,
    step: int,
    device: torch.device,
) -> WindowOutput:
    if isinstance(est_windows, Tensor):
        return _overlap_add_tensor_output(
            est_windows,
            waveform=waveform,
            step=step,
            device=device,
        )

    return {
        key: _overlap_add_tensor_output(
            value,
            waveform=waveform,
            step=step,
            device=device,
        )
        for key, value in est_windows.items()
    }


@torch.inference_mode()
def overlap_add(
    waveform: Tensor,
    window_size: int = -1,
    step: int = None,
    use_vmap: bool = False,
    verbose: bool = True,
    *,
    func: Callable[[Tensor], WindowOutput] = None,
    **vmap_kwds,
) -> WindowOutput:
    """
    Apply overlap-add processing to a waveform using a provided function.

    This function splits the input waveform into overlapping windows, applies
    a processing function to each window, then reconstructs the output using
    the overlap-add method.
    
    Args:
        waveform: Input tensor of shape (channels, samples)
        window_size: Size of processing windows. If -1, process entire waveform
        step: Step size between windows. Defaults to window_size//2 if None
        use_vmap: Whether to use torch.vmap for vectorized processing
        verbose: Whether to show progress bar when not using vmap
        func: Callable that processes individual windows
        **vmap_kwds: Additional arguments passed to torch.vmap

    Returns:
        Processed waveform with same shape as input, or a dict of waveforms
    """
    device = waveform.device

    # Handle case where no windowing is requested
    if window_size == -1:
        return func(waveform)

    # Set default step size to 50% overlap
    if step is None:
        assert window_size % 2 == 0
        step = window_size // 2

    # Create overlapping windows using unfold operation
    # Resulting shape: (channels, num_windows, window_size)
    windows = waveform.unfold(-1, window_size, step=step)

    # Rearrange to (num_windows, channels, window_size)
    windows: Tensor = rearrange(windows, "c n t -> n c t")

    # Process windows either with vectorized map or sequential loop
    if use_vmap:
        # Use torch.vmap for vectorized processing across windows
        est_windows = torch.vmap(
            func,
            randomness="different",
            **vmap_kwds
        )(windows)  # Shape: (num_windows, channels, processed_window_size)
    else:
        # Process windows sequentially with optional progress bar
        est_windows: list[WindowOutput] = []
        pbar = range(windows.size(0))
        if verbose:
            pbar = tqdm(pbar)

        for i in pbar:
            est_windows.append(func(windows[i]))

        est_windows = _stack_window_outputs(est_windows)

    return _overlap_add_output(
        est_windows,
        waveform=waveform,
        step=step,
        device=device,
    )
# EOF
