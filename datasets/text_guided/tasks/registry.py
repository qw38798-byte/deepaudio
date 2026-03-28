class TaskRegistry:
    _registry = {}

    @classmethod
    def register(cls, name: str):
        def decorator(task_cls):
            if name in cls._registry:
                registered = cls._registry[name]
                raise ValueError(
                    f"Task '{name}' has been registered by '{registered.__name__}'."
                )
            cls._registry[name] = task_cls
            return task_cls
        return decorator

    @classmethod
    def get(cls, name: str):
        if name not in cls._registry:
            all_names = ", ".join(sorted(cls._registry.keys()))
            raise KeyError(f"Unknown text-guided task '{name}'. Available: {all_names}")
        return cls._registry[name]

    @classmethod
    def list_all(cls):
        return sorted(cls._registry.keys())
