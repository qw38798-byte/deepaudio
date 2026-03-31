from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from torch import Tensor, nn

from .utils import export_property


LayerMonitor = Dict[str, Tensor]
GroupedMonitor = Dict[str, LayerMonitor]


@dataclass
class MOEMonitor:
    grouped_monitor: GroupedMonitor

    @classmethod
    def from_module(cls, module: nn.Module, *, property: str = "monitor") -> "MOEMonitor":
        experts_monitor = export_property(module, property=property)
        return cls(cls.group_experts_monitor(experts_monitor))

    @staticmethod
    def group_experts_monitor(monitor_dict: Dict[str, Tensor]) -> GroupedMonitor:
        layer_groups: GroupedMonitor = {}

        for key, value in monitor_dict.items():
            if "/expert_means" in key:
                layer = key.replace("/expert_means", "")
                layer_groups.setdefault(layer, {})["means"] = value
            elif "/expert_vars" in key:
                layer = key.replace("/expert_vars", "")
                layer_groups.setdefault(layer, {})["vars"] = value
            elif "/alpha" in key:
                layer = key.replace("/alpha", "")
                layer_groups.setdefault(layer, {})["alpha"] = value
            elif "/temperature" in key:
                layer = key.replace("/temperature", "")
                layer_groups.setdefault(layer, {})["temperature"] = value
            elif "/expert_usage" in key:
                layer = key.replace("/expert_usage", "")
                layer_groups.setdefault(layer, {})["usage"] = value
            elif "/dropout" in key:
                layer = key.replace("/dropout", "")
                layer_groups.setdefault(layer, {})["dropout"] = value

        return layer_groups

    def select_layers(
        self,
        required_keys: Iterable[str],
        *,
        max_layers: int | None = None,
    ) -> List[Tuple[str, LayerMonitor]]:
        required = set(required_keys)
        layer_items = [
            (layer_name, layer_monitor)
            for layer_name, layer_monitor in sorted(self.grouped_monitor.items(), key=lambda x: x[0])
            if required.issubset(layer_monitor.keys())
        ]
        if max_layers is not None:
            layer_items = layer_items[:max_layers]
        return layer_items
