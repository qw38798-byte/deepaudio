class CriterionRegistry:
    _registry = {}
    @classmethod
    def register(cls, name):
        def decorator(model_class):
            cls._registry[name] = model_class
            return model_class
        return decorator

    @classmethod
    def get(cls, name):
        return cls._registry[name]

    @classmethod
    def create(cls, name, **kwargs):
        return cls.get(name)(**kwargs)

    @classmethod
    def list_all(cls):
        return list(cls._registry.keys())


class LossRegistry:
    _registry = {}
    @classmethod
    def register(cls, name):
        def decorator(model_class):
            cls._registry[name] = model_class
            return model_class
        return decorator

    @classmethod
    def get(cls, name):
        return cls._registry[name]

    @classmethod
    def list_all(cls):
        return list(cls._registry.keys())
# EOF