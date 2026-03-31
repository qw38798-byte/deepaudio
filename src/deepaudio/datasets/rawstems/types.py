from enum import StrEnum


# Paper: https://arxiv.org/html/2505.21827v1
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


class SubStem(StrEnum):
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
    PrimaryStem.BASS,
    PrimaryStem.SYNTHESIZERS,
    # PrimaryStem.MISC,
    # PrimaryStem.MISC_ROOM,
]


PRIMARY_TO_SUB = {
    PrimaryStem.VOCALS: [SubStem.LEAD_VOCAL], # SubStem.BACKING_VOCAL, SubStem.GROUP_VOCALS],
    PrimaryStem.RHYTHM: [SubStem.DRUM_KITS, SubStem.PERCUSSIONS],
    PrimaryStem.GUITAR: [SubStem.ACOUSTIC_GUITAR, SubStem.ELECTRIC_GUITAR],
    PrimaryStem.KEYBOARDS: [SubStem.ACOUSTIC_PIANO, SubStem.ELECTRIC_PIANO, SubStem.ORGAN], # SubStem.MELLOTRONS,
    PrimaryStem.ORCHESTRA: [SubStem.WOODWINDS], # SubStem.STRINGS, SubStem.BRASS,
    PrimaryStem.SYNTHESIZERS: [SubStem.SYNTHESIZERS],
    PrimaryStem.BASS: [SubStem.BASS],
    # PrimaryStem.MISC: [SubStem.MISC],
    # PrimaryStem.MISC_ROOM: [SubStem.MISC_ROOM],
}


SUB_TO_PRIMARY = {
    SubStem.LEAD_VOCAL: PrimaryStem.VOCALS,
    # SubStem.BACKING_VOCAL: PrimaryStem.VOCALS,
    # SubStem.GROUP_VOCALS: PrimaryStem.VOCALS,

    SubStem.DRUM_KITS: PrimaryStem.RHYTHM,
    SubStem.PERCUSSIONS: PrimaryStem.RHYTHM,

    SubStem.ACOUSTIC_GUITAR: PrimaryStem.GUITAR,
    SubStem.ELECTRIC_GUITAR: PrimaryStem.GUITAR,

    SubStem.ACOUSTIC_PIANO: PrimaryStem.KEYBOARDS,
    SubStem.ELECTRIC_PIANO: PrimaryStem.KEYBOARDS,
    # SubStem.MELLOTRONS: PrimaryStem.KEYBOARDS,
    SubStem.ORGAN: PrimaryStem.KEYBOARDS,

    # SubStem.STRINGS: PrimaryStem.ORCHESTRA,
    # SubStem.BRASS: PrimaryStem.ORCHESTRA,
    SubStem.WOODWINDS: PrimaryStem.ORCHESTRA,

    SubStem.SYNTHESIZERS: PrimaryStem.SYNTHESIZERS,

    SubStem.BASS: PrimaryStem.BASS,

    # SubStem.MISC: PrimaryStem.MISC,

    # SubStem.MISC_ROOM: PrimaryStem.MISC_ROOM,
}
