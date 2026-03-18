from torch import nn


def export_property(module: nn.Module, prefix: str = "", property: str = "monitor"):
    layer_index = 0
    monitor = {}

    for name, module in module.named_children():
        prefix = name

        def save_monitor(module):
            nonlocal monitor
            nonlocal layer_index
            if hasattr(module, property):
                if isinstance(getattr(module, property), dict):
                    monitor |= {
                        prefix + f"/layer_{layer_index}/" + k: v
                        for k, v in getattr(module, property).items()
                    }
                else:
                    monitor[prefix + f"/layer_{layer_index}/{property}"] = getattr(module, property)
                layer_index += 1

        module.apply(save_monitor)
    return monitor