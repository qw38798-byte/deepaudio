class RegistryABC:
    _registry = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._registry = {}

    @classmethod
    def register(cls, name):
        def decorator(model_class):
            assert name not in cls._registry.keys(), f"{name} has been registered by {cls._registry[name]}"
            cls._registry[name] = model_class
            return model_class
        return decorator

    @classmethod
    def get(cls, name):
        return cls._registry[name]

    @classmethod
    def create(cls, name, *args, **kwargs):
        return cls.get(name)(*args, **kwargs)

    @classmethod
    def list_all(cls):
        return list(cls._registry.keys())
# EOF
