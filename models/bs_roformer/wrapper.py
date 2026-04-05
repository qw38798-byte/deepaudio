from models.deepaudio_separator import DeepAudioSeparatorBase


class BSRoformerSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "bs_roformer"


class BSConformerSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "bs_conformer"


class MelBandRoformerSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "mel_band_roformer"


class MelBandConformerSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "mel_band_conformer"


class BSRoformerExperimentalSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "bs_roformer_experimental"


class MelBandRoformerExperimentalSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "mel_band_roformer_experimental"
