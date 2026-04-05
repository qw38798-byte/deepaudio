from models.deepaudio_separator import DeepAudioSeparatorBase


class SCNetSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "scnet"


class SCNetTranSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "scnet_tran"


class SCNetMaskedSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "scnet_masked"
