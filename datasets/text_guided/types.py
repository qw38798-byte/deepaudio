from enum import StrEnum, auto

from ..types import DATASET


class PRIMARY(StrEnum):
    VOCALS: str = 'Voc' # lead vocal (LV), backing vocal (BV), and group vocals (GV)
    RHYTHM: str = 'Rhy' # drum kits (DK) and percussions (PERC)
    GUITAR: str = 'Gtr' # acoustic (AG) and electric guitar (EG)
    KEYBOARDS: str = 'Kbs' # acoustic piano (PN), electric piano (EP), mellotrons (MTR), and organs (OR)
    ORCHESTRA: str = 'Orch' # strings (STR), brass (BR), and woodwinds (WW)
    SYNTHESIZERS: str = 'Synth' # various electronic synthesizer sounds
    BASS: str = 'Bass' # various bass sounds
    # MISC: str = 'Misc' # other signals (bells, effects, etc.)
    # MISC_ROOM: str = "MiscRoom"


class SUBCATEGORY(StrEnum):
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


SOURCE = PRIMARY | SUBCATEGORY


ENABLED_SUBS = {
    PRIMARY.VOCALS: [SUBCATEGORY.LEAD_VOCAL], # SUBCATEGORY.GROUP_VOCALS], # SUBCATEGORY.BACKING_VOCAL,
    PRIMARY.RHYTHM: [SUBCATEGORY.DRUM_KITS, SUBCATEGORY.PERCUSSIONS],
    PRIMARY.GUITAR: [SUBCATEGORY.ACOUSTIC_GUITAR, SUBCATEGORY.ELECTRIC_GUITAR],
    PRIMARY.KEYBOARDS: [SUBCATEGORY.ACOUSTIC_PIANO, SUBCATEGORY.ELECTRIC_PIANO,  SUBCATEGORY.ORGAN], # SUBCATEGORY.MELLOTRONS,
    PRIMARY.ORCHESTRA: [SUBCATEGORY.WOODWINDS], # SUBCATEGORY.STRINGS, SUBCATEGORY.BRASS,
    PRIMARY.SYNTHESIZERS: [SUBCATEGORY.SYNTHESIZERS],
    PRIMARY.BASS: [SUBCATEGORY.BASS],
    # PRIMARY.MISC: [SUBCATEGORY.MISC],
    # PRIMARY.MISC_ROOM: [SUBCATEGORY.MISC_ROOM],
}

TO_SUBCATEGORY = ENABLED_SUBS

TO_PRIMARY = {
    sub: primary
    for primary, subs in TO_SUBCATEGORY.items()
    for sub in subs
}


class OPERATION(StrEnum):
    VOLUME_ADJUST: str = auto()
    REMOVE: str = auto()
