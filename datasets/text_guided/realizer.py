from .protocol import Instruction
from .types import SOURCE, PRIMARY, SUBCATEGORY


class InstructionRealizer:
    """
    Convert Instruction objects into natural language.
    """

    _PRIMARY_MAP = {
        PRIMARY.VOCALS: "vocals",
        PRIMARY.RHYTHM: "rhythm",
        PRIMARY.GUITAR: "guitar",
        PRIMARY.KEYBOARDS: "keyboards",
        PRIMARY.ORCHESTRA: "orchestra",
        PRIMARY.SYNTHESIZERS: "synthesizers",
        PRIMARY.BASS: "bass",
    }
    _SUB_MAP = {
        SUBCATEGORY.LEAD_VOCAL: "lead vocal",
        # SUBCATEGORY.BACKING_VOCAL: "backing vocal",
        # SUBCATEGORY.GROUP_VOCALS: "group vocals",
        SUBCATEGORY.DRUM_KITS: "drum kits",
        SUBCATEGORY.PERCUSSIONS: "percussions",
        SUBCATEGORY.ACOUSTIC_GUITAR: "acoustic guitar",
        SUBCATEGORY.ELECTRIC_GUITAR: "electric guitar",
        SUBCATEGORY.ACOUSTIC_PIANO: "acoustic piano",
        SUBCATEGORY.ELECTRIC_PIANO: "electric piano",
        # SUBCATEGORY.MELLOTRONS: "mellotrons",
        SUBCATEGORY.ORGAN: "organ",
        # SUBCATEGORY.STRINGS: "strings",
        # SUBCATEGORY.BRASS: "brass",
        SUBCATEGORY.WOODWINDS: "woodwinds",
        SUBCATEGORY.SYNTHESIZERS: "synthesizers",
        SUBCATEGORY.BASS: "bass",
    }

    def realize(self, instruction: Instruction) -> str:
        prefix = "for" if instruction.scope == "for" else "except"
        source_str = self._format_source(instruction.source)

        if hasattr(instruction.operation, "to_natural_str"):
            op_desc = instruction.operation.to_natural_str()
        else:
            op_desc = instruction.operation.to_standard_str()

        return f"{prefix} {source_str} {op_desc}"

    @staticmethod
    def _format_source(source: SOURCE) -> str:
        # Expand abbreviations based on types.py comments
        if source in InstructionRealizer._PRIMARY_MAP:
            return InstructionRealizer._PRIMARY_MAP[source]
        if source in InstructionRealizer._SUB_MAP:
            return InstructionRealizer._SUB_MAP[source]
        return str(getattr(source, "value", source))
