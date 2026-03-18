import re
import os
import glob
import pickle
import warnings
from pathlib import Path
from typing import Any, Literal, Dict, Tuple

import torch
from torch import nn, Tensor
from lightning import pytorch as pl
from lightning.pytorch.utilities.model_summary import summarize as _summarize


def _parse_ckpt_name(file_name: str):
    """
    Parse the epoch and step number from a checkpoint file_name.

    Args:
        file_name (str): The file_name of the checkpoint.
        verbose (bool): Print a message if the file_name is invalid.

    Returns:
        tuple: A tuple containing the epoch and step number. If the file_name is invalid, returns (-1, -1).

    Examples:
        >>> parse_ckpt_name("epoch=10-step=200.ckpt", verbose=True)
        (10, 200)
        >>> parse_ckpt_name("invalid.ckpt", verbose=True)
        (-1, -1)
        >>> parse_ckpt_name("invalid.ckpt", verbose=False)
        (-1, -1)
    """
    match = re.match(r'.*epoch=(\d+)-step=(\d+)\.ckpt', file_name)
    if match:
        epoch, step = map(int, match.groups())
        return epoch, step

    warnings.warn(f"Invalid Checkpoint file_name: {file_name}")
    return -1, -1


def _parse_ckpt_mtime(file_path: str):
    """
    Get the modification time of a checkpoint file.

    Args:
        file_path (str): Path to the checkpoint file.

    Returns:
        float: The modification time of the checkpoint file.
    """
    return os.path.getmtime(file_path)


def all_checkpoints(
    workspace: str,
    prefix: str | None = None,
    suffix: str | None = None
):
    prefix= f"{prefix}" if prefix else ""
    file_name = f"*_{suffix}.ckpt" if suffix else "*.ckpt"

    ckpt_files = glob.glob(prefix + file_name, root_dir=workspace)

    if not ckpt_files:
        warnings.warn(f"No checkpoints found in {workspace}.")
        return None

    return [Path(workspace) / file for file in ckpt_files]


SORT_KEY = Literal["mtime", "name"]


def load_checkpoint(
    workspace: Path,
    prefix: str | None = None,
    suffix: str | None = None,
    sort_key: SORT_KEY = "mtime",
):
    """
    Load a checkpoint from the specified workspace.

    Args:
        workspace (Path): The path to the workspace.
        sort_key (Literal["mtime", "name"]): The key to sort the checkpoints by.

    Returns:
        Path: The path to the latest checkpoint.
    """
    ckpt_files = all_checkpoints(workspace, prefix=prefix, suffix=suffix)

    workspace = Path(workspace)

    match sort_key:
        case "name":
            def sort_key(file_name):
                epoch, step = _parse_ckpt_name(file_name)
                return (epoch, step)
        case "mtime":

            def sort_key(file_name):
                return _parse_ckpt_mtime(workspace / file_name)
        case _:
            raise ValueError(f"Unsupported sort_key: {sort_key}")

    latest_ckpt = max(ckpt_files, key=sort_key)
    return workspace / latest_ckpt


def _compile_state_dict(
    state_dict: Dict[str, Tensor],
    module_names: Tuple[str, ...] = ('encoder', 'decoder', 'quantizer'),
):
    new_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith(module_names):
            parts = key.split('.', 1)  # 只分割第一个点
            new_key = f"{parts[0]}._orig_mod.{parts[1]}"
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value

    return new_state_dict


def compile_checkpoint(
    checkpoint_path: str,
    output_path: str = None,
    module_names: Tuple[str, ...] = ('encoder', 'decoder', 'quantizer'),
    lightning: bool = None
):
    checkpoint_path = str(checkpoint_path)
    module_names = tuple(module_names)

    warnings.warn(
        f"Compiling checkpoint: {checkpoint_path} with module names: {module_names}, "
        f"running `torch.load` with map_location='cpu' and weights_only=False."
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if lightning is None:
        lightning = isinstance(checkpoint, dict) and "state_dict" in checkpoint.keys()

    if lightning:
        checkpoint['state_dict'] = _compile_state_dict(checkpoint['state_dict'], module_names)
    else:
        checkpoint = _compile_state_dict(checkpoint, module_names)

    if output_path is None:
        output_path = checkpoint_path.replace('.ckpt', '_compiled.ckpt')

    torch.save(checkpoint, output_path)
    print(f"Compiled checkpoint saved to: {output_path}")
    return output_path


def extract_state_dict(state_dict: Dict[str, Tensor]):
    if "state_dict" in state_dict.keys():
        state_dict = state_dict["state_dict"]

    new_state_dict = {}
    prefixes_to_remove = [
        "model._orig_mod.",
        "model.",
        "_orig_mod.",
    ]

    for key, value in state_dict.items():
        new_key = key
        for prefix in prefixes_to_remove:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
                break
        new_state_dict[new_key] = value
    return new_state_dict


def load_from_legacy(
    model: nn.Module,
    legacy: nn.Module,
    suffixs: Tuple[str, ...] = ("_expert_means", "_expert_vars"),
    new_module: str = "adt"
):
    state_dict = legacy.state_dict()

    for key, value in state_dict.items():
        replaced = False
        for suffix in suffixs:
            if key.endswith(suffix):
                new_key = key.replace(suffix, f"{new_module}.{suffix}")
                model.state_dict()[new_key] = value
                replaced = True
        if not replaced:
            model.state_dict()[key] = value


def is_serializable(obj) -> bool:
    try:
        data = pickle.dumps(obj)
        loaded = pickle.loads(data)

        if hasattr(obj, '__dict__'):
            if obj.__dict__ != loaded.__dict__:
                warnings.warn(f"Object is not serializable: {obj}")
                return False

        return True

    except Exception as e:
        warnings.warn(f"Object is not serializable: {e}")
        return False


def summarize(
    model: nn.Module,
    example_input_array: Any = None,
    max_depth: int = 2,
    device: str = "cuda",
) -> str:
    """
    Print a Lightning-style model summary.

    Args:
        model: Target model. Can be `nn.Module` or `pl.LightningModule`.
        example_input_array: Optional example input used by Lightning summary
            to infer input/output shapes.
        max_depth: Maximum nested module depth shown in summary.

    Returns:
        The rendered summary string.
    """
    class _SummaryModule(pl.LightningModule):
        def __init__(self, wrapped: nn.Module, example_input_array: Tensor = None):
            super().__init__()
            self.model = wrapped
            if example_input_array is not None:
                self.example_input_array = example_input_array

        def forward(self, *args, **kwargs):
            return self.model(*args, **kwargs)

    summary = _summarize(_SummaryModule(model, example_input_array).to(device), max_depth=max_depth)
    return summary
# EOF
