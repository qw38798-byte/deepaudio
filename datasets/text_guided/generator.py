import random
from typing import Dict, List

from torch import Tensor

from .types import SOURCE, SUBCATEGORY, TO_PRIMARY, OPERATION
from .registry import OperationRegistry
from .operation.abc import Operation
from .protocol import Instruction


class TextInstructionGenerator:
    """
    Generate random instructions in the format:
    for/except {source} {op} {params}
    """

    def __init__(
        self,
        allow_exclude: bool = True,
        allow_include: bool = False,
        operations: List[OPERATION] = (OPERATION.REMOVE,),
        allowed_sources: List[SOURCE] | None = None,
    ):
        assert allow_exclude or allow_include
        self.allow_exclude = allow_exclude
        self.allow_include = allow_include
        self.operations = operations
        self.allowed_sources = allowed_sources

    def __call__(self, waveform_dict: Dict[SOURCE, List[Tensor]]) -> Instruction:
        if not waveform_dict:
            raise ValueError("waveform_dict is empty")

        source = self._sample_source(waveform_dict)
        tracks = waveform_dict.get(source)
        if tracks is None:
            # primary might not be present in dict; fall back to any sub track
            sub_sources = [s for s in waveform_dict.keys() if s in SUBCATEGORY]
            if not sub_sources:
                raise ValueError(f"no tracks for source: {source}")
            tracks = waveform_dict[random.choice(sub_sources)]
        if not tracks:
            raise ValueError(f"no tracks for source: {source}")

        source_prefix = self._sample_prefix()
        op = self._sample_operation(tracks[0])
        return Instruction(scope=source_prefix, source=source, operation=op)

    def _sample_prefix(self) -> str:
        choices = []
        if self.allow_include:
            choices.append("for")
        if self.allow_exclude:
            choices.append("except")
        return random.choice(choices)

    def _sample_source(self, waveform_dict: Dict[SOURCE, List[Tensor]]) -> SOURCE:
        keys = list(waveform_dict.keys())
        if self.allowed_sources is not None:
            keys = [k for k in keys if k in self.allowed_sources]
            if not keys:
                raise ValueError("allowed_sources has no overlap with waveform_dict keys")
        derived_primaries = []
        for key in keys:
            if key in SUBCATEGORY:
                primary = TO_PRIMARY[key]
                if primary not in keys:
                    derived_primaries.append(primary)
        candidates = keys + derived_primaries
        return random.choice(candidates)

    @staticmethod
    def _format_source(source: SOURCE) -> str:
        return getattr(source, "value", str(source))

    def _sample_operation(self, waveform: Tensor) -> Operation:
        op_name = random.choice(self.operations)
        op_cls: Operation = OperationRegistry.get(op_name)
        return op_cls.generate_for(waveform)
