from dataclasses import replace

from deepaudio.protocol.lightning import CallbackConfig, CallbackType


from ..callback import CallbackConfigRegistry


class CallbackMixin:
    callback_types: tuple[CallbackType, ...]
    _callback_kwargs: dict[CallbackType, CallbackConfig] | None

    def _default_callback_kwargs(self):
        _callback_kwargs = {
            callback_type: CallbackConfigRegistry.get(callback_type)()
            for callback_type in self.callback_types
        }
        return _callback_kwargs

    def update_callback_kwargs(self, callback_type: CallbackType, **kwargs):
        if self._callback_kwargs is None:
            self._callback_kwargs = self._default_callback_kwargs()

        self._callback_kwargs[callback_type] = replace(
            self._callback_kwargs[callback_type],
            **kwargs
        )

    def configure_callbacks(self):
        if self._callback_kwargs is None:
            self._callback_kwargs = self._default_callback_kwargs()

        callbacks = []
        for callback_type in self.callback_types:
            callbacks.append(
                self._callback_kwargs[callback_type].create()
            )
        return callbacks
