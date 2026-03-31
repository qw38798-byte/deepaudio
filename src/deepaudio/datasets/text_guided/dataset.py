import random
from pathlib import Path
from typing import Any, Sequence

import torchaudio
from torch.utils.data import Dataset

from deepaudio.protocol.dataset import AudioDataset

from ..jamendo import Jamendo
from ..musdb_hq import MUSDB_HQ
from ..rawstems import RawStems
from ..types import DatasetName
from .handler import Handler
from .protocol import TaskName, Triplet
from .tasks import TaskRegistry


def _normalize_task(task: TaskName | str) -> TaskName:
    if isinstance(task, TaskName):
        return task
    return TaskName(task)


def _normalize_dataset_name(dataset_name: DatasetName | str) -> DatasetName:
    if isinstance(dataset_name, DatasetName):
        return dataset_name
    return DatasetName(dataset_name)


def _as_task_list(tasks: TaskName | str | Sequence[TaskName | str] | None) -> list[TaskName]:
    if tasks is None:
        return []
    if isinstance(tasks, (TaskName, str)):
        return [_normalize_task(tasks)]
    return [_normalize_task(task) for task in tasks]


def _as_dataset_list(
    datasets: DatasetName | str | Sequence[DatasetName | str] | None,
) -> list[DatasetName]:
    if datasets is None:
        return []
    if isinstance(datasets, (DatasetName, str)):
        return [_normalize_dataset_name(datasets)]
    return [_normalize_dataset_name(dataset_name) for dataset_name in datasets]


class TextGuided(Dataset):
    TASK_DATASET_SUPPORT: dict[TaskName, tuple[DatasetName, ...]] = {
        TaskName.INPAINTING: (DatasetName.MUSDB_HQ, DatasetName.RAWSTEMS, DatasetName.JAMENDO),
        TaskName.SEPARATION: (DatasetName.MUSDB_HQ, DatasetName.RAWSTEMS, DatasetName.JAMENDO),
        TaskName.RECOMPOSITION: (DatasetName.MUSDB_HQ, DatasetName.JAMENDO),
    }

    def __init__(
        self,
        tasks: TaskName | str | Sequence[TaskName | str] | None = None,
        datasets: DatasetName | str | Sequence[DatasetName | str] | None = None,
        *,
        num_channels: int = 2,
        duration: float | None = 4.0,
        sample_rate: int = 44100,
        task_kwargs_map: dict[TaskName | str, dict[str, Any]] | None = None,
        dataset_kwargs_map: dict[DatasetName | str, dict[str, Any]] | None = None,
        steps_per_epoch: int = 100_000,
        seed: int | None = None,
        separator: Any | None = None,
        return_task_name: bool = False,
        return_dataset_name: bool = False,
    ):
        super().__init__()

        self.tasks = _as_task_list(tasks)
        if not self.tasks:
            self.tasks = list(self.supported_tasks())

        self.dataset_names = _as_dataset_list(datasets)
        if not self.dataset_names:
            supported_dataset_union = {
                dataset_name
                for task in self.tasks
                for dataset_name in self.supported_datasets_for(task)
            }
            self.dataset_names = sorted(supported_dataset_union)

        self.datasets_for_task = {
            task: [
                dataset_name
                for dataset_name in self.dataset_names
                if dataset_name in self.supported_datasets_for(task)
            ]
            for task in self.tasks
        }
        unsupported_tasks = [
            task
            for task, supported_datasets in self.datasets_for_task.items()
            if not supported_datasets
        ]

        if unsupported_tasks:
            task_text = ", ".join(map(str, unsupported_tasks))
            raise ValueError(
                f"No compatible datasets were provided for tasks: {task_text}"
            )

        if separator is None:
            tasks_requiring_separator = [
                task
                for task in self.tasks
                if DatasetName.JAMENDO in self.datasets_for_task[task]
                and task in {TaskName.SEPARATION, TaskName.RECOMPOSITION}
            ]
            if tasks_requiring_separator:
                task_text = ", ".join(map(str, tasks_requiring_separator))
                raise ValueError(
                    f"Tasks {task_text} require `separator` when using {DatasetName.JAMENDO}."
                )

        self.rng = random.Random(seed)
        self.handler = Handler(seed=seed, separator=separator)
        self.sample_rate = sample_rate
        self.steps_per_epoch = steps_per_epoch
        self.return_task_name = return_task_name
        self.return_dataset_name = return_dataset_name

        normalized_task_kwargs_map = {
            _normalize_task(task): dict(kwargs)
            for task, kwargs in (task_kwargs_map or {}).items()
        }
        normalized_dataset_kwargs_map = {
            _normalize_dataset_name(dataset_name): dict(kwargs)
            for dataset_name, kwargs in (dataset_kwargs_map or {}).items()
        }

        self.datasets = {
            dataset_name: self._build_dataset(
                dataset_name=dataset_name,
                num_channels=num_channels,
                duration=duration,
                sample_rate=sample_rate,
                dataset_kwargs=normalized_dataset_kwargs_map.get(dataset_name),
            )
            for dataset_name in self.dataset_names
        }
        self.task_impls = {
            task: TaskRegistry.get(task)(
                handler=self.handler,
                **normalized_task_kwargs_map.get(task, {}),
            )
            for task in self.tasks
        }

    @classmethod
    def supported_tasks(cls) -> tuple[TaskName, ...]:
        return tuple(cls.TASK_DATASET_SUPPORT.keys())

    @classmethod
    def supported_datasets_for(cls, task: TaskName | str) -> tuple[DatasetName, ...]:
        return cls.TASK_DATASET_SUPPORT[_normalize_task(task)]

    def _build_dataset(
        self,
        *,
        dataset_name: DatasetName,
        num_channels: int,
        duration: float | None,
        sample_rate: int,
        dataset_kwargs: dict[str, Any] | None,
    ) -> AudioDataset:
        kwargs = dict(dataset_kwargs or {})
        kwargs.setdefault("num_channels", num_channels)
        kwargs.setdefault("duration", duration)
        kwargs.setdefault("sample_rate", sample_rate)

        match dataset_name:
            case DatasetName.MUSDB_HQ:
                base_dataset = MUSDB_HQ(**kwargs)
            case DatasetName.RAWSTEMS:
                base_dataset = RawStems(**kwargs)
            case DatasetName.JAMENDO:
                base_dataset = Jamendo(**kwargs)
            case _:
                raise ValueError(f"Unsupported dataset for TextGuided: {dataset_name}")

        return base_dataset

    def __getitem__(self, index: int):
        task = self.rng.choice(self.tasks)
        dataset_name = self.rng.choice(self.datasets_for_task[task])
        dataset = self.datasets[dataset_name]
        triplet: Triplet = self.task_impls[task].build_triplet(dataset)

        outputs: list[Any] = []
        if self.return_task_name:
            outputs.append(task)
        if self.return_dataset_name:
            outputs.append(dataset_name)
        outputs.extend(
            [triplet.input_waveform, triplet.prompt, triplet.target_waveform]
        )
        return tuple(outputs)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def export(self, save_dir: str | Path = "assets"):
        save_dir = Path(save_dir) / self.__class__.__name__
        save_dir.mkdir(parents=True, exist_ok=True)

        sample = self[0]
        input_waveform = sample[-3]
        prompt = sample[-2]
        target_waveform = sample[-1]

        torchaudio.save(
            str(save_dir / "input.wav"),
            input_waveform,
            sample_rate=self.sample_rate,
        )
        torchaudio.save(
            str(save_dir / "target.wav"),
            target_waveform,
            sample_rate=self.sample_rate,
        )
        torchaudio.save(
            str(save_dir / "difference.wav"),
            target_waveform - input_waveform,
            sample_rate=self.sample_rate,
        )
        (save_dir / "prompt.txt").write_text(f"{prompt}\n", encoding="utf-8")
