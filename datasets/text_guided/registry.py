from deepaudio.utils.registry import RegistryABC


class OperationRegistry(RegistryABC):
    _registry = {}
    @classmethod
    def register(cls, name):
        def decorator(operation_class):
            if name in cls._registry:
                registered_class = cls._registry[name]
                raise ValueError(
                    f"'{name}' has been registered by '{registered_class.__name__}'."
                )
            operation_class._registered_name = name
            cls._registry[name] = operation_class
            operation_class._registry = cls
            return operation_class
        return decorator