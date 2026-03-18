from enum import StrEnum, auto
from typing import List, Dict


class DATASET(StrEnum):
    MUSDB_HQ: str = auto()
    RAWSTEMS: str = auto()
    BTPAB: str = auto()
    URBAN: str = auto()
    DAPS: str = auto()
    DNS4: str = auto()
    COMMON_VOICE: str = auto()
    VCTK: str = auto()
    JAMENDO: str = auto()
    AUDIOSET: str = auto()


class LABEL(StrEnum):
    # =========================== MUSDB ===========================
    VOCALS: str = auto()
    BASS: str = auto()
    DRUMS: str = auto()
    OTHER: str = auto()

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

    # BASS: str = "Bass" # various bass sounds

    MISC: str = "Misc" # other signals (bells, effects, etc.)
    MISC_ROOM: str = "MiscRoom"

    @classmethod
    def get(cls, label: str):
        match label:
            case "Bass":
                return cls.BASS
            case _:
                return label



# Paper: https://arxiv.org/html/2505.21827v1
class STEM(StrEnum):
    VOCALS: str = 'Voc' # lead vocal (LV), backing vocal (BV), and group vocals (GV)
    RHYTHM: str = 'Rhy' # drum kits (DK) and percussions (PERC)
    GUITAR: str = 'Gtr' # acoustic (AG) and electric guitar (EG)
    KEYBOARDS: str = 'Kbs' # acoustic piano (PN), electric piano (EP), mellotrons (MTR), and organs (OR)
    ORCHESTRA: str = 'Orch' # strings (STR), brass (BR), and woodwinds (WW)
    SYNTHESIZERS: str = 'Synth' # various electronic synthesizer sounds
    BASS: str = 'Bass' # various bass sounds
    MISC: str = 'Misc' # other signals (bells, effects, etc.)

    # MiscRoom: Room microphones (capturing entire room ambience)
    # MiscRoom is presented in the paper but not in the actual files.

    @classmethod
    def get(cls, label: str | LABEL):
        if label in STEM:
            return label

        if isinstance(label, str):
            label = LABEL.get(label)

        match label:
            case LABEL.BASS:
                return STEM.BASS

            case LABEL.VOCALS | LABEL.LEAD_VOCAL | LABEL.BACKING_VOCAL | LABEL.GROUP_VOCALS:
                return STEM.VOCALS

            case LABEL.DRUMS | LABEL.DRUM_KITS | LABEL.PERCUSSIONS:
                return STEM.RHYTHM

            case LABEL.ACOUSTIC_GUITAR | LABEL.ELECTRIC_GUITAR:
                return STEM.GUITAR

            case LABEL.ACOUSTIC_PIANO | LABEL.ELECTRIC_PIANO | LABEL.MELLOTRONS | LABEL.ORGAN:
                return STEM.KEYBOARDS

            case LABEL.STRINGS | LABEL.BRASS | LABEL.WOODWINDS:
                return STEM.ORCHESTRA

            case LABEL.SYNTHESIZERS:
                return STEM.SYNTHESIZERS

            case LABEL.MISC | LABEL.MISC_ROOM:
                return STEM.MISC

            case _:
                return None


STEM_TO_LABELS: Dict[STEM, List[LABEL]] = {
    STEM.VOCALS: [LABEL.LEAD_VOCAL, LABEL.BACKING_VOCAL, LABEL.GROUP_VOCALS],
    STEM.RHYTHM: [LABEL.DRUM_KITS, LABEL.PERCUSSIONS],
    STEM.GUITAR: [LABEL.ACOUSTIC_GUITAR, LABEL.ELECTRIC_GUITAR],
    STEM.KEYBOARDS: [LABEL.ACOUSTIC_PIANO, LABEL.ELECTRIC_PIANO, LABEL.MELLOTRONS, LABEL.ORGAN],
    STEM.ORCHESTRA: [LABEL.STRINGS, LABEL.BRASS, LABEL.WOODWINDS],
    STEM.SYNTHESIZERS: [LABEL.SYNTHESIZERS],
    STEM.BASS: [LABEL.BASS],
    STEM.MISC: [LABEL.MISC, LABEL.MISC_ROOM],
}


def stem_to_labels(stem: str):
    return STEM_TO_LABELS[STEM.get(stem)]
# EOF