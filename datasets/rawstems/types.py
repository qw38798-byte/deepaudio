from enum import StrEnum


# Paper: https://arxiv.org/html/2505.21827v1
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


class SUB(StrEnum):
    LEAD_VOCAL: str = "LV"
    # BACKING_VOCAL: str = "BV"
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

PRIMARY_NO_SUB = [
    PRIMARY.BASS,
    PRIMARY.SYNTHESIZERS,
    # PRIMARY.MISC,
    # PRIMARY.MISC_ROOM,
]


PRIMARY_TO_SUB = {
    PRIMARY.VOCALS: [SUB.LEAD_VOCAL], # SUB.BACKING_VOCAL, SUB.GROUP_VOCALS],
    PRIMARY.RHYTHM: [SUB.DRUM_KITS, SUB.PERCUSSIONS],
    PRIMARY.GUITAR: [SUB.ACOUSTIC_GUITAR, SUB.ELECTRIC_GUITAR],
    PRIMARY.KEYBOARDS: [SUB.ACOUSTIC_PIANO, SUB.ELECTRIC_PIANO, SUB.ORGAN], # SUB.MELLOTRONS,
    PRIMARY.ORCHESTRA: [SUB.WOODWINDS], # SUB.STRINGS, SUB.BRASS,
    PRIMARY.SYNTHESIZERS: [SUB.SYNTHESIZERS],
    PRIMARY.BASS: [SUB.BASS],
    # PRIMARY.MISC: [SUB.MISC],
    # PRIMARY.MISC_ROOM: [SUB.MISC_ROOM],
}


SUB_TO_PRIMARY = {
    SUB.LEAD_VOCAL: PRIMARY.VOCALS,
    # SUB.BACKING_VOCAL: PRIMARY.VOCALS,
    # SUB.GROUP_VOCALS: PRIMARY.VOCALS,

    SUB.DRUM_KITS: PRIMARY.RHYTHM,
    SUB.PERCUSSIONS: PRIMARY.RHYTHM,

    SUB.ACOUSTIC_GUITAR: PRIMARY.GUITAR,
    SUB.ELECTRIC_GUITAR: PRIMARY.GUITAR,

    SUB.ACOUSTIC_PIANO: PRIMARY.KEYBOARDS,
    SUB.ELECTRIC_PIANO: PRIMARY.KEYBOARDS,
    # SUB.MELLOTRONS: PRIMARY.KEYBOARDS,
    SUB.ORGAN: PRIMARY.KEYBOARDS,

    # SUB.STRINGS: PRIMARY.ORCHESTRA,
    # SUB.BRASS: PRIMARY.ORCHESTRA,
    SUB.WOODWINDS: PRIMARY.ORCHESTRA,

    SUB.SYNTHESIZERS: PRIMARY.SYNTHESIZERS,

    SUB.BASS: PRIMARY.BASS,

    # SUB.MISC: PRIMARY.MISC,

    # SUB.MISC_ROOM: PRIMARY.MISC_ROOM,
}
