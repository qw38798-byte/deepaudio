from typing import Dict, List

from torch import Tensor
from .protocol import Instruction
from .types import SOURCE, PRIMARY, TO_SUBCATEGORY


class TextInstructionExecutor:
    def execute(
        self,
        waveform_dict: Dict[SOURCE, List[Tensor]],
        instruction: Instruction,
    ) -> Dict[SOURCE, List[Tensor]]:
        source_prefix = instruction.scope
        source = instruction.source
        operation = instruction.operation

        targets = self._resolve_targets(waveform_dict, source_prefix, source)

        for target_source in targets:
            if target_source not in waveform_dict:
                continue
            tracks = waveform_dict[target_source]
            for i in range(len(tracks)):
                tracks[i] = operation.apply_(tracks[i])

        return waveform_dict

    def _resolve_targets(
        self,
        waveform_dict: Dict[SOURCE, List[Tensor]],
        prefix: str,
        source: SOURCE,
    ) -> List[SOURCE]:
        """
        Target resolution rules:
        - waveform_dict keeps independent sources only.
        - primary/sub relationships are handled here.
        - "for PRIMARY" targets PRIMARY (if present) + all subcategories present.
        - "except PRIMARY" excludes PRIMARY (if present) + all subcategories.
        """
        keys = list(waveform_dict.keys())
        if prefix == "for":
            if source in PRIMARY:
                return self._expand_primary_targets(keys, source)
            return [source]

        if prefix == "except":
            if source in PRIMARY:
                excluded = {source} | set(TO_SUBCATEGORY[source])
                return [s for s in keys if s not in excluded]
            return [s for s in keys if s != source]

        return [source]

    @staticmethod
    def _expand_primary_targets(keys: List[SOURCE], primary: SOURCE) -> List[SOURCE]:
        targets: List[SOURCE] = []
        if primary in keys:
            targets.append(primary)
        targets += [s for s in TO_SUBCATEGORY[primary] if s in keys]
        return targets
# EOF
