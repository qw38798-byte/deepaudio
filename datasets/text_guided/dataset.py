from pathlib import Path
from typing import List, Tuple

import torchaudio
from torch import Tensor
from torch.utils.data import Dataset

from .database import DataBase
from .generator import TextInstructionGenerator
from .executer import TextInstructionExecutor
from .realizer import InstructionRealizer

from .types import SOURCE


class TextGuided(Dataset):
    # TODO: instruction of generation tasks
    def __init__(
        self,
        num_channels: int = 2,
        duration: float = 4.0,
        sample_rate: int = 44100,
        sources: List[SOURCE] = None,
        max_num_sources: int = None,
        max_num_tracks_per_source: int = 2,
        allow_exclude: bool = True,
        allow_include: bool = False,
        allowed_sources: List[SOURCE] | None = None,
        steps_per_epoch: int = 100_000
    ):
        super().__init__()

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

        self.database = DataBase(
            num_channels=num_channels,
            duration=duration,
            sample_rate=sample_rate,
            sources=sources,
            required_sources=None or allowed_sources,
            max_num_sources=max_num_sources,
            max_num_tracks_per_source=max_num_tracks_per_source,
        )
        self.generator = TextInstructionGenerator(
            allow_exclude=allow_exclude,
            allow_include=allow_include,
            allowed_sources=allowed_sources,
        )
        self.executor = TextInstructionExecutor()
        self.realizer = InstructionRealizer()

        self.steps_per_epoch = steps_per_epoch

    def __getitem__(self, idx: int) -> Tuple[Tensor, str, Tensor]:
        waveform_dict = self.database[idx]
        instruction = self.generator(waveform_dict)
        natural_instruction = self.realizer.realize(instruction)

        input_waveform = _mix_waveform_dict(waveform_dict)
        processed_dict = self.executor.execute(waveform_dict, instruction)
        output_waveform = _mix_waveform_dict(processed_dict)

        return input_waveform, natural_instruction, output_waveform

    def export(self, save_dir: Path = None):
        if save_dir is None:
            save_dir = f"assets"

        save_dir = Path(save_dir) / self.__class__.__name__
        save_dir.mkdir(parents=True, exist_ok=True)

        input_waveform, natural_instruction, output_waveform = self[0]

        print(natural_instruction)

        torchaudio.save(
            f"{save_dir}/input.mp3",
            input_waveform,
            sample_rate=self.sample_rate
        )

        torchaudio.save(
            f"{save_dir}/output.mp3",
            output_waveform,
            sample_rate=self.sample_rate
        )

        torchaudio.save(
            f"{save_dir}/difference.mp3",
            input_waveform - output_waveform,
            sample_rate=self.sample_rate
        )

    def __len__(self):
        return self.steps_per_epoch


def _mix_waveform_dict(waveform_dict):
    mix: Tensor = sum(sum(tracks) for tracks in waveform_dict.values())
    peak = mix.abs().max()
    if peak > 1:
        mix = mix / peak
    return mix
