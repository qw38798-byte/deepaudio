from deepaudio.utils.registry import RegistryABC


class ExpertRegistry(RegistryABC):
    @classmethod
    def create(cls, name, in_features: int, out_features: int, **kwargs):
        return cls._registry[name](
            in_features=in_features,
            out_features=out_features,
            **kwargs
        )
# EOF