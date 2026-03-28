from enum import StrEnum, auto

from ..types import DatasetName


class PrimaryStem(StrEnum):
    VOCALS: str = 'Voc' # lead vocal (LV), backing vocal (BV), and group vocals (GV)
    RHYTHM: str = 'Rhy' # drum kits (DK) and percussions (PERC)
    GUITAR: str = 'Gtr' # acoustic (AG) and electric guitar (EG)
    KEYBOARDS: str = 'Kbs' # acoustic piano (PN), electric piano (EP), mellotrons (MTR), and organs (OR)
    ORCHESTRA: str = 'Orch' # strings (STR), brass (BR), and woodwinds (WW)
    SYNTHESIZERS: str = 'Synth' # various electronic synthesizer sounds
    BASS: str = 'Bass' # various bass sounds
    # MISC: str = 'Misc' # other signals (bells, effects, etc.)
    # MISC_ROOM: str = "MiscRoom"


class Subcategory(StrEnum):
    LEAD_VOCAL: str = "LV"
    # BACKING_VOCAL: str = "BV" # too many silences
    # GROUP_VOCALS: str = "GRP"

    DRUM_KITS: str = "DK"
    PERCUSSIONS: str = "PERC"

    ACOUSTIC_GUITAR: str = "AG"
    ELECTRIC_GUITAR: str = "EG"

    ACOUSTIC_PIANO: str = "PN"
    ELECTRIC_PIANO: str = "EP"
    # MELLOTRONS: str = "MTR"
    ORGAN: str = "OR"

    # STRINGS: str = "STR"
    # BRASS: str = "BR"
    WOODWINDS: str = "WW"

    SYNTHESIZERS: str = "Synth"

    BASS: str = "Bass"

    # MISC: str = "Misc"

    # MISC_ROOM: str = "MiscRoom"


SourceName = PrimaryStem | Subcategory


ENABLED_SUBS = {
    PrimaryStem.VOCALS: [Subcategory.LEAD_VOCAL], # Subcategory.GROUP_VOCALS], # Subcategory.BACKING_VOCAL,
    PrimaryStem.RHYTHM: [Subcategory.DRUM_KITS, Subcategory.PERCUSSIONS],
    PrimaryStem.GUITAR: [Subcategory.ACOUSTIC_GUITAR, Subcategory.ELECTRIC_GUITAR],
    PrimaryStem.KEYBOARDS: [Subcategory.ACOUSTIC_PIANO, Subcategory.ELECTRIC_PIANO,  Subcategory.ORGAN], # Subcategory.MELLOTRONS,
    PrimaryStem.ORCHESTRA: [Subcategory.WOODWINDS], # Subcategory.STRINGS, Subcategory.BRASS,
    PrimaryStem.SYNTHESIZERS: [Subcategory.SYNTHESIZERS],
    PrimaryStem.BASS: [Subcategory.BASS],
    # PrimaryStem.MISC: [Subcategory.MISC],
    # PrimaryStem.MISC_ROOM: [Subcategory.MISC_ROOM],
}

TO_SUBCATEGORY = ENABLED_SUBS

TO_PRIMARY = {
    sub: primary
    for primary, subs in TO_SUBCATEGORY.items()
    for sub in subs
}


class OperationType(StrEnum):
    VOLUME_ADJUST: str = auto()
    REMOVE: str = auto()
