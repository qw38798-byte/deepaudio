from enum import StrEnum, auto
from typing import Dict, TypeAlias, Union


class DatasetName(StrEnum):
    MUSDB_HQ: str = auto()
    RAWSTEMS: str = auto()
    A2B: str = auto()
    BTPAB: str = auto()
    URBAN: str = auto()
    DAPS: str = auto()
    JAMENDO: str = auto()
    VCTK: str = auto()
    AUDIOSET: str = auto()
    COMMON_VOICE: str = auto()
    DAC: str = auto()


class SourceName(StrEnum):
    # =========================== MUSDB ===========================
    VOCALS: str = auto()
    BASS: str = auto()
    DRUMS: str = auto()
    OTHER: str = auto()


class StemName(StrEnum):
    # =========================== RawStems ========================
    LEAD_VOCAL: str = "LV"
    BACKING_VOCAL: str = "BV"
    GROUP_VOCALS: str = "GRP"

    DRUM_KITS: str = "DK"
    PERCUSSIONS: str = "PERC"

    ACOUSTIC_GUITAR: str = "AG"
    ELECTRIC_GUITAR: str = "EG"

    ACOUSTIC_PIANO: str = "PN"
    ELECTRIC_PIANO: str = "EP"
    MELLOTRONS: str = "MTR"
    ORGAN: str = "OR"

    STRINGS: str = "STR"
    BRASS: str = "BR"
    WOODWINDS: str = "WW"

    SYNTHESIZERS: str = "Synth" # various electronic synthesizer sounds

    BASS: str = "Bass" # various bass sounds

    MISC: str = "Misc" # other signals (bells, effects, etc.)
    MISC_ROOM: str = "MiscRoom"


SegmentCount: TypeAlias = int
TrackName: TypeAlias = str


TrackProfile = Dict[Union[SourceName, StemName], SegmentCount]
DatasetProfile = Dict[TrackName, TrackProfile]
AllProfiles = Dict[DatasetName, DatasetProfile]