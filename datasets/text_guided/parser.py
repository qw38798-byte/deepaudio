import re

from .protocol import Instruction, Operation
from .types import SOURCE, PRIMARY, SUBCATEGORY
from .registry import OperationRegistry


class InstructionParser:
    """
    Parse standard instructions in the format:
    - for/except {source} {op} {params}
    """

    _PATTERN = re.compile(r'^(for|except)\s*(\S+)\s*([A-Za-z_]+)\s*(.*)$')

    def parse(self, instruction: str) -> Instruction:
        scope, source, op = self._parse_instruction(instruction)
        return Instruction(scope=scope, source=source, operation=op)

    def _parse_instruction(self, instruction: str):
        text = instruction.strip()
        match = self._PATTERN.match(text)
        if not match:
            raise ValueError(f"invalid instruction format: {instruction}")

        scope, source_token, op_token, params = match.groups()
        source = self._parse_source(source_token)
        op = self._parse_operation(op_token, params)
        return scope, source, op

    @staticmethod
    def _parse_source(token: str) -> SOURCE:
        token_norm = token.strip().lower()
        for enum in list(PRIMARY) + list(SUBCATEGORY):
            if token_norm == enum.name.lower() or token_norm == str(enum.value).lower():
                return enum
        raise ValueError(f"unknown source token: {token}")

    @staticmethod
    def _resolve_operation_key(op_token: str):
        token_norm = op_token.strip().lower()
        for key in OperationRegistry.list_all():
            key_name = key.name.lower() if hasattr(key, "name") else str(key).lower()
            key_value = str(key).lower()
            if token_norm == key_name or token_norm == key_value:
                return key
        raise ValueError(f"unknown operation: {op_token}")

    def _parse_operation(self, op_token: str, params: str):
        op_key = self._resolve_operation_key(op_token)
        op_cls: Operation = OperationRegistry.get(op_key)
        params = params.strip()
        if params in ("", "none", "null"):
            return op_cls()
        standard = f"{op_key}: {params}"
        return op_cls.from_standard_str(standard)
