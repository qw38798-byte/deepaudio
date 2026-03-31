from enum import StrEnum, auto
from typing import List, Dict


class DatasetName(StrEnum):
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


class LabelName(StrEnum):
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
class StemName(StrEnum):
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
    def get(cls, label: str | LabelName):
        if label in StemName:
            return label

        if isinstance(label, str):
            label = LabelName.get(label)

        match label:
            case LabelName.BASS:
                return StemName.BASS

            case LabelName.VOCALS | LabelName.LEAD_VOCAL | LabelName.BACKING_VOCAL | LabelName.GROUP_VOCALS:
                return StemName.VOCALS

            case LabelName.DRUMS | LabelName.DRUM_KITS | LabelName.PERCUSSIONS:
                return StemName.RHYTHM

            case LabelName.ACOUSTIC_GUITAR | LabelName.ELECTRIC_GUITAR:
                return StemName.GUITAR

            case LabelName.ACOUSTIC_PIANO | LabelName.ELECTRIC_PIANO | LabelName.MELLOTRONS | LabelName.ORGAN:
                return StemName.KEYBOARDS

            case LabelName.STRINGS | LabelName.BRASS | LabelName.WOODWINDS:
                return StemName.ORCHESTRA

            case LabelName.SYNTHESIZERS:
                return StemName.SYNTHESIZERS

            case LabelName.MISC | LabelName.MISC_ROOM:
                return StemName.MISC

            case _:
                return None


STEM_TO_LABELS: Dict[StemName, List[LabelName]] = {
    StemName.VOCALS: [LabelName.LEAD_VOCAL, LabelName.BACKING_VOCAL, LabelName.GROUP_VOCALS],
    StemName.RHYTHM: [LabelName.DRUM_KITS, LabelName.PERCUSSIONS],
    StemName.GUITAR: [LabelName.ACOUSTIC_GUITAR, LabelName.ELECTRIC_GUITAR],
    StemName.KEYBOARDS: [LabelName.ACOUSTIC_PIANO, LabelName.ELECTRIC_PIANO, LabelName.MELLOTRONS, LabelName.ORGAN],
    StemName.ORCHESTRA: [LabelName.STRINGS, LabelName.BRASS, LabelName.WOODWINDS],
    StemName.SYNTHESIZERS: [LabelName.SYNTHESIZERS],
    StemName.BASS: [LabelName.BASS],
    StemName.MISC: [LabelName.MISC, LabelName.MISC_ROOM],
}


def stem_to_labels(stem: str):
    return STEM_TO_LABELS[StemName.get(stem)]
# EOF