"""
Specification, assembler, disassembler, and interpreter
for LLDB dataformatter bytecode.

See https://lldb.llvm.org/resources/formatterbytecode.html for more details.
"""

from __future__ import annotations

# Work around the fact that one of the local files is called
# types.py, which breaks some versions of python.
import os, sys

path = os.path.abspath(os.path.dirname(__file__))
if path in sys.path:
    sys.path.remove(path)

import re
import io
import ast
import enum
import shlex
import textwrap
from copy import copy
from dataclasses import dataclass
from typing import (
    Any,
    BinaryIO,
    Callable,
    Optional,
    Sequence,
    TextIO,
    Tuple,
    Union,
    cast,
)

# The record format version emitted by this module. Version 3 adds a category
# name to the record, which applies to all of the record's formatters. Version 3
# uses the version 2 calling convention.
BINARY_VERSION = 3

# Types
type_String = 1
type_Int = 2
type_UInt = 3
type_Object = 4
type_Type = 5

# Opcodes
opcode = dict()


def define_opcode(n, mnemonic, name):
    globals()["op_" + name] = n
    if mnemonic:
        opcode[mnemonic] = n
    opcode[n] = mnemonic


define_opcode(1, "dup", "dup")
define_opcode(2, "drop", "drop")
define_opcode(3, "pick", "pick")
define_opcode(4, "over", "over")
define_opcode(5, "swap", "swap")
define_opcode(6, "rot", "rot")

define_opcode(0x10, "{", "begin")
define_opcode(0x11, "if", "if")
define_opcode(0x12, "ifelse", "ifelse")
define_opcode(0x13, "return", "return")

define_opcode(0x20, None, "lit_uint")
define_opcode(0x21, None, "lit_int")
define_opcode(0x22, None, "lit_string")
define_opcode(0x23, None, "lit_selector")
define_opcode(0x24, None, "lit_integer")
define_opcode(0x25, "null", "lit_null")

define_opcode(0x2A, "as_int", "as_int")
define_opcode(0x2B, "as_uint", "as_uint")
define_opcode(0x2C, "is_null", "is_null")

define_opcode(0x30, "+", "plus")
define_opcode(0x31, "-", "minus")
define_opcode(0x32, "*", "mul")
define_opcode(0x33, "/", "div")
define_opcode(0x34, "%", "mod")
define_opcode(0x35, "<<", "shl")
define_opcode(0x36, ">>", "shr")

define_opcode(0x40, "&", "and")
define_opcode(0x41, "|", "or")
define_opcode(0x42, "^", "xor")
define_opcode(0x43, "~", "not")

define_opcode(0x50, "=", "eq")
define_opcode(0x51, "!=", "neq")
define_opcode(0x52, "<", "lt")
define_opcode(0x53, ">", "gt")
define_opcode(0x54, "=<", "le")
define_opcode(0x55, ">=", "ge")

define_opcode(0x60, "call", "call")

define_opcode(0x70, "dict", "dict")
define_opcode(0x71, "dict_set", "dict_set")
define_opcode(0x72, "dict_get", "dict_get")
define_opcode(0x73, "dict_has", "dict_has")

# Function signatures
sig_summary = 0
sig_init = 1
sig_get_num_children = 2
sig_get_child_index = 3
sig_get_child_at_index = 4
sig_get_value = 5
sig_update = 6

SIGNATURES = {
    "summary": sig_summary,
    "init": sig_init,
    "get_num_children": sig_get_num_children,
    "get_child_index": sig_get_child_index,
    "get_child_at_index": sig_get_child_at_index,
    "get_value": sig_get_value,
    "update": sig_update,
}

SIGNATURE_NAMES = "|".join(SIGNATURES.keys())
SIGNATURE_IDS = {v: k for k, v in SIGNATURES.items()}

# Selectors
selector = dict()


def define_selector(n, name):
    globals()["sel_" + name] = n
    selector["@" + name] = n
    selector[n] = "@" + name


define_selector(0, "summary")
define_selector(1, "type_summary")

define_selector(0x10, "get_num_children")
define_selector(0x11, "get_child_at_index")
define_selector(0x12, "get_child_with_name")
define_selector(0x13, "get_child_index")
define_selector(0x15, "get_type")
define_selector(0x14, "get_parent")
define_selector(0x16, "get_template_argument_type")
define_selector(0x17, "cast")
define_selector(0x18, "get_synthetic_value")
define_selector(0x19, "get_non_synthetic_value")
define_selector(0x20, "get_value")
define_selector(0x21, "get_value_as_unsigned")
define_selector(0x22, "get_value_as_signed")
define_selector(0x23, "get_value_as_address")
define_selector(0x24, "clone")
define_selector(0x25, "get_pointee_type")
define_selector(0x26, "get_byte_size")
define_selector(0x27, "create_child_at_offset")
define_selector(0x28, "get_byte_stride")
define_selector(0x29, "create_value_from_address")

define_selector(0x40, "read_memory_byte")
define_selector(0x41, "read_memory_uint32")
define_selector(0x42, "read_memory_int32")
define_selector(0x43, "read_memory_unsigned")
define_selector(0x44, "read_memory_signed")
define_selector(0x45, "read_memory_address")
define_selector(0x46, "read_memory")

define_selector(0x50, "fmt")
define_selector(0x51, "sprintf")
define_selector(0x52, "strlen")


################################################################################
# Assembler.
################################################################################

_SIGNATURE_LABEL = re.compile(f"@(?:{SIGNATURE_NAMES}):$")


def _tokenize(assembler: str) -> list[str]:
    """Convert string of assembly into tokens."""
    # With one exception, tokens are sequences of non-space characters.
    # The one exception is string literals, which may have spaces.

    # To parse strings, which can contain escaped contents, use a "Friedl
    # unrolled loop". The high level of such a regex is:
    #     open normal* ( special normal* )* close
    # which for string literals is:
    string_literal = r'" [^"\\]* (?: \\. [^"\\]* )* "'

    return re.findall(rf"{string_literal} | \S+", assembler, re.VERBOSE)


def _segment_by_signature(input: list[str]) -> list[Tuple[str, list[str]]]:
    """Segment the input tokens along signature labels."""
    segments = []

    # Loop state
    signature = None
    tokens = []

    for token in input:
        if _SIGNATURE_LABEL.match(token):
            if signature:
                segments.append((signature, tokens))
            signature = token[1:-1]  # strip leading @, trailing :
            tokens = []
        else:
            tokens.append(token)

    if signature:
        segments.append((signature, tokens))

    return segments


@dataclass
class BytecodeSection:
    """Abstraction of the data serialized to __lldbformatters sections."""

    type_name: str
    flags: int
    signatures: list[Tuple[str, bytes]]
    # Name of the category the record's formatters are added to. An empty name
    # means the "default" category.
    category: str = ""

    def validate(self):
        seen = set()
        for sig, _ in self.signatures:
            if sig in seen:
                raise ValueError(f"duplicate signature: {sig}")
            seen.add(sig)

    def _to_binary(self) -> bytes:
        bin = bytearray()
        bin.extend(_to_uleb(len(self.type_name)))
        bin.extend(bytes(self.type_name, encoding="utf-8"))
        category = bytes(self.category, encoding="utf-8")
        bin.extend(_to_uleb(len(category)))
        bin.extend(category)
        bin.extend(_to_uleb(self.flags))
        for sig, bc in self.signatures:
            bin.extend(_to_byte(SIGNATURES[sig]))
            bin.extend(_to_uleb(len(bc)))
            bin.extend(bc)

        return bytes(bin)

    def write_binary(self, output: BinaryIO) -> None:
        self.validate()

        bin = self._to_binary()
        output.write(_to_byte(BINARY_VERSION))
        output.write(_to_uleb(len(bin)))
        output.write(self._to_binary())

    def write_source(self, output: TextIO, language: str) -> None:
        if language == "c":
            self.write_c(output)
        elif language == "swift":
            self.write_swift(output)

    class _CBuilder:
        """Helper class for emitting binary data as a C-string literal."""

        entries: list[Tuple[str, str]]

        def __init__(self) -> None:
            self.entries = []

        def emit_byte(self, x: int, comment: str) -> None:
            self.emit_bytes(_to_byte(x), comment)

        def emit_uleb(self, x: int, comment: str) -> None:
            self.emit_bytes(_to_uleb(x), comment)

        def emit_bytes(self, x: bytes, comment: str) -> None:
            # Construct zero pemited hex values with length two.
            string = "".join(f"\\x{b:02x}" for b in x)
            self.emit_string(string, comment)

        def emit_string(self, string: str, comment: str) -> None:
            self.entries.append((f'"{string}"', comment))

    class _SwiftBuilder:
        """Helper class for emitting binary data as a Swift tuple literal."""

        entries: list[Tuple[bytes, str]]

        def __init__(self) -> None:
            self.entries = []

        def emit_byte(self, x: int, comment: str) -> None:
            self.emit_bytes(_to_byte(x), comment)

        def emit_uleb(self, x: int, comment: str) -> None:
            self.emit_bytes(_to_uleb(x), comment)

        def emit_bytes(self, x: bytes, comment: str) -> None:
            self.entries.append((x, comment))

        def emit_string(self, string: str, comment: str) -> None:
            self.emit_bytes(string.encode(), comment)

        @property
        def type_decl(self):
            total_bytes = sum((len(bs) for bs, _ in self.entries))
            element_list = ", ".join(["UInt8"] * total_bytes)
            return f"({element_list})"

    def _build(self, builder) -> None:
        size = len(self._to_binary())
        builder.emit_byte(BINARY_VERSION, "version")
        builder.emit_uleb(size, "remaining record size")
        builder.emit_uleb(len(self.type_name), "type name size")
        builder.emit_string(self.type_name, "type name")
        builder.emit_uleb(len(self.category.encode()), "category size")
        if self.category:
            builder.emit_string(self.category, "category")
        builder.emit_uleb(self.flags, "flags")
        for sig, bc in self.signatures:
            builder.emit_byte(SIGNATURES[sig], f"sig_{sig}")
            builder.emit_uleb(len(bc), "program size")
            builder.emit_bytes(bc, "program")

    def write_c(self, output: TextIO) -> None:
        self.validate()

        builder = self._CBuilder()
        self._build(builder)

        print(
            textwrap.dedent(
                """
                #ifdef __APPLE__
                #define FORMATTER_SECTION "__DATA_CONST,__lldbformatters"
                #else
                #define FORMATTER_SECTION ".lldbformatters"
                #endif
                """
            ),
            file=output,
        )
        print(
            "__attribute__((used, section(FORMATTER_SECTION)))",
            file=output,
        )
        var_name = re.sub(r"\W", "_", self.type_name)
        print(f"unsigned char _{var_name}_formatter[] =", file=output)
        indent = "    "
        for string, comment in builder.entries:
            print(f"{indent}// {comment}", file=output)
            print(f"{indent}{string}", file=output)
        print(";", file=output)

    def write_swift(self, output: TextIO) -> None:
        self.validate()

        builder = self._SwiftBuilder()
        self._build(builder)

        print(
            textwrap.dedent(
                """\
                #if swift(>=6.3) && !objectFormat(Wasm)
                #if objectFormat(MachO)
                @section("__DATA_CONST,__lldbformatters")
                #else
                @section(".lldbformatters")
                #endif
                @used"""
            ),
            file=output,
        )
        print(
            f"let `{self.type_name} formatter`: {builder.type_decl} = (",
            file=output,
        )
        indent = "    "
        for bs, comment in builder.entries:
            print(f"{indent}// {comment}", file=output)
            byte_list = ", ".join(f"0x{b:02x}" for b in bs)
            print(f"{indent}{byte_list},", file=output)
        print(")", file=output)
        print("#endif", file=output)  # swift(>=6.3)


def assemble_file(type_name: str, input: TextIO, category: str = "") -> BytecodeSection:
    input_tokens = _tokenize(input.read())
    signatures = []
    for sig, tokens in _segment_by_signature(input_tokens):
        if tokens:
            signatures.append((sig, assemble_tokens(tokens)))

    return BytecodeSection(type_name, flags=0, signatures=signatures, category=category)


def assemble(assembly: str) -> bytes:
    return assemble_tokens(_tokenize(assembly))


def assemble_tokens(tokens: list[str]) -> bytes:
    """Assemble assembly into bytecode"""
    # This is a stack of all in-flight/unterminated blocks.
    bytecode = [bytearray()]

    def emit(byte):
        bytecode[-1].append(byte)

    tokens.reverse()
    while tokens:
        tok = tokens.pop()
        if tok == "":
            pass
        elif tok == "{":
            bytecode.append(bytearray())
        elif tok == "}":
            block = bytecode.pop()
            emit(op_begin)
            emit(len(block))  # FIXME: uleb
            bytecode[-1].extend(block)
        elif tok[0].isdigit() or (tok[0] == "-" and tok[1:2].isdigit()):
            if tok[-1] == "u":
                emit(op_lit_uint)
                emit(int(tok[:-1]))  # FIXME
            else:
                # With the introduction of op_lit_integer, op_lit_int is no
                # longer emitted by the assembler.
                emit(op_lit_integer)
                bytecode[-1].extend(_to_sleb(int(tok)))
        elif tok[0] == "@":
            emit(op_lit_selector)
            emit(selector[tok])
        elif tok[0] == '"':
            # Remove backslash escaping '"' and '\'.
            s = re.sub(r'\\(["\\])', r"\1", tok[1:-1]).encode()
            emit(op_lit_string)
            emit(len(s))
            bytecode[-1].extend(s)
        else:
            emit(opcode[tok])
    assert len(bytecode) == 1  # unterminated {
    return bytes(bytecode[0])


################################################################################
# Disassembler.
################################################################################


def disassemble_file(input: BinaryIO, output: TextIO) -> None:
    stream = io.BytesIO(input.read())

    version = stream.read(1)[0]
    if not (1 <= version <= BINARY_VERSION):
        raise ValueError(f"unknown binary version: {version}")

    record_size = _from_uleb(stream)
    stream.truncate(stream.tell() + record_size)

    name_size = _from_uleb(stream)
    _type_name = stream.read(name_size).decode()
    if version >= 3:
        category_size = _from_uleb(stream)
        _category = stream.read(category_size).decode()
    _flags = _from_uleb(stream)

    while True:
        sig_byte = stream.read(1)
        if not sig_byte:
            break
        sig_name = SIGNATURE_IDS[sig_byte[0]]
        body_size = _from_uleb(stream)
        bc = stream.read(body_size)
        asm, _ = disassemble(bc)
        print(f"@{sig_name}: {asm}", file=output)


def disassemble(bytecode: bytes) -> Tuple[str, list[int]]:
    """Disassemble bytecode into (assembly, token starts)"""
    asm = ""
    all_bytes = list(bytecode)
    all_bytes.reverse()
    blocks = []
    tokens = [0]

    def next_byte():
        """Fetch the next byte in the bytecode and keep track of all
        in-flight blocks"""
        for i in range(len(blocks)):
            blocks[i] -= 1
        tokens.append(len(asm))
        return all_bytes.pop()

    while all_bytes:
        b = next_byte()
        if b == op_begin:
            asm += "{"
            length = next_byte()
            blocks.append(length)
        elif b == op_lit_uint:
            b = next_byte()
            asm += str(b)  # FIXME uleb
            asm += "u"
        elif b == op_lit_int:
            b = next_byte()
            asm += str(b)
        elif b == op_lit_integer:
            asm += str(_from_sleb(next_byte))
        elif b == op_lit_selector:
            b = next_byte()
            asm += selector[b]
        elif b == op_lit_string:
            length = next_byte()
            s = '"'
            for _ in range(length):
                c = chr(next_byte())
                if c in ('"', "\\"):
                    s += "\\"
                s += c
            s += '"'
            asm += s
        else:
            asm += opcode[b]

        while blocks and blocks[-1] == 0:
            asm += " }"
            blocks.pop()

        if all_bytes:
            asm += " "

    if blocks:
        asm += "ERROR"
    return asm, tokens


################################################################################
# Interpreter.
################################################################################


# A replacement in an llvm::formatv format string, as supported by formatter
# bytecode. Replacements are automatically indexed, so there is no index.
_FMT_REPLACEMENT = r"""
    \{
    (?: , [^{}:]* )?  # optional layout, which may not contain "{", "}", or ":"
    (?: : [^{}]* )?   # optional options, which may not contain "{" or "}"
    \}
"""

# Tokens of an llvm::formatv format string, as supported by formatter bytecode.
# Every character of a format string is part of exactly one token. The
# replacement pattern is inserted with %, since the braces in the pattern would
# each need to be escaped in an f-string.
_FMT_TOKEN = re.compile(
    r"""
      \{\{      # escaped brace
    | (?: %s )  # replacement
    | \{        # invalid replacement
    | [^{]+     # literal text
    """
    % _FMT_REPLACEMENT,
    re.VERBOSE,
)


def _parse_fmt(fmt: str) -> list[Union[str, int]]:
    """Parse an llvm::formatv format string into literals (str) and
    replacement indexes (int). Adjacent literals are merged, so two items in a
    row are never both literals.

    As in version 2 of the bytecode, replacements are automatically indexed:

        "{" [ "," layout ] [ ":" options ] "}"

    Explicit indexes are not supported. Layouts and options are accepted, but
    are not yet supported, and are ignored."""

    items: list[Union[str, int]] = []
    literal = ""
    next_index = 0
    for match in _FMT_TOKEN.finditer(fmt):
        token = match.group()
        if token == "{{":
            literal += "{"
        elif token == "{":
            raise ValueError(
                f"invalid replacement in format string at offset {match.start()}"
            )
        elif token.startswith("{"):
            if literal:
                items.append(literal)
                literal = ""
            items.append(next_index)
            next_index += 1
        else:
            literal += token
    if literal:
        items.append(literal)
    return items


def count_fmt_params(fmt: str) -> int:
    """Count the number of parameters in a format string"""
    return sum(isinstance(item, int) for item in _parse_fmt(fmt))


def formatv(fmt: str, args: list) -> str:
    """Format args with an llvm::formatv format string"""
    return "".join(
        item if isinstance(item, str) else str(args[item]) for item in _parse_fmt(fmt)
    )


def interpret(bytecode: bytes, control: list, data: list, tracing: bool = False):
    """Interpret bytecode"""
    frame = []
    frame.append((0, len(bytecode)))

    def trace():
        """print a trace of the execution for debugging purposes"""

        def fmt(d):
            if isinstance(d, int):
                return str(d)
            if isinstance(d, str):
                return d
            return repr(type(d))

        pc, end = frame[-1]
        asm, tokens = disassemble(bytecode)
        print(
            "=== frame = {1}, data = {2}, opcode = {0}".format(
                opcode[b], frame, [fmt(d) for d in data]
            )
        )
        print(asm)
        print(" " * (tokens[pc]) + "^")

    def next_byte():
        """Fetch the next byte and update the PC"""
        pc, end = frame[-1]
        assert pc < len(bytecode)
        b = bytecode[pc]
        frame[-1] = pc + 1, end
        # At the end of a block?
        while pc >= end:
            frame.pop()
            if not frame:
                return None
            pc, end = frame[-1]
            if pc >= end:
                return None
            b = bytecode[pc]
            frame[-1] = pc + 1, end
        return b

    while frame[-1][0] < len(bytecode):
        b = next_byte()
        if b == None:
            break
        if tracing:
            trace()
        # Data stack manipulation.
        if b == op_dup:
            data.append(data[-1])
        elif b == op_drop:
            data.pop()
        elif b == op_pick:
            data.append(data[data.pop()])
        elif b == op_over:
            data.append(data[-2])
        elif b == op_swap:
            x = data.pop()
            y = data.pop()
            data.append(x)
            data.append(y)
        elif b == op_rot:
            z = data.pop()
            y = data.pop()
            x = data.pop()
            data.append(z)
            data.append(x)
            data.append(y)

        # Control stack manipulation.
        elif b == op_begin:
            length = next_byte()
            pc, end = frame[-1]
            control.append((pc, pc + length))
            frame[-1] = pc + length, end
        elif b == op_if:
            if data.pop():
                frame.append(control.pop())
        elif b == op_ifelse:
            if data.pop():
                control.pop()
                frame.append(control.pop())
            else:
                frame.append(control.pop())
                control.pop()
        elif b == op_return:
            control.clear()
            return data[-1]

        # Literals.
        elif b == op_lit_uint:
            b = next_byte()  # FIXME uleb
            data.append(int(b))
        elif b == op_lit_int:
            b = next_byte()  # FIXME uleb
            data.append(int(b))
        elif b == op_lit_integer:
            data.append(_from_sleb(next_byte))
        elif b == op_lit_selector:
            b = next_byte()
            data.append(b)
        elif b == op_lit_string:
            length = next_byte()
            s = ""
            while length:
                s += chr(next_byte())
                length -= 1
            data.append(s)
        elif b == op_lit_null:
            data.append(None)

        elif b == op_as_uint:
            pass
        elif b == op_as_int:
            pass
        elif b == op_is_null:
            data.append(1 if data.pop() == None else 0)

        # Arithmetic, logic, etc.
        elif b == op_plus:
            data.append(data.pop() + data.pop())
        elif b == op_minus:
            data.append(-data.pop() + data.pop())
        elif b == op_mul:
            data.append(data.pop() * data.pop())
        elif b == op_div:
            y = data.pop()
            data.append(data.pop() / y)
        elif b == op_mod:
            y = data.pop()
            data.append(data.pop() % y)
        elif b == op_shl:
            y = data.pop()
            data.append(data.pop() << y)
        elif b == op_shr:
            y = data.pop()
            data.append(data.pop() >> y)
        elif b == op_and:
            data.append(data.pop() & data.pop())
        elif b == op_or:
            data.append(data.pop() | data.pop())
        elif b == op_xor:
            data.append(data.pop() ^ data.pop())
        elif b == op_not:
            data.append(~int(data.pop()))
        elif b == op_eq:
            data.append(data.pop() == data.pop())
        elif b == op_neq:
            data.append(data.pop() != data.pop())
        elif b == op_lt:
            data.append(data.pop() > data.pop())
        elif b == op_gt:
            data.append(data.pop() < data.pop())
        elif b == op_le:
            data.append(data.pop() >= data.pop())
        elif b == op_ge:
            data.append(data.pop() <= data.pop())

        # Function calls.
        elif b == op_call:
            sel = data.pop()
            if sel == sel_summary:
                data.append(data.pop().GetSummary())
            elif sel == sel_get_num_children:
                data.append(data.pop().GetNumChildren())
            elif sel == sel_get_child_at_index:
                index = data.pop()
                valobj = data.pop()
                data.append(valobj.GetChildAtIndex(index))
            elif sel == sel_get_child_with_name:
                name = data.pop()
                valobj = data.pop()
                data.append(valobj.GetChildMemberWithName(name))
            elif sel == sel_get_child_index:
                name = data.pop()
                valobj = data.pop()
                data.append(valobj.GetIndexOfChildWithName(name))
            elif sel == sel_get_type:
                data.append(data.pop().GetType())
            elif sel == sel_get_parent:
                valobj = data.pop()
                data.append(valobj.GetParent())
            elif sel == sel_get_template_argument_type:
                n = data.pop()
                valobj = data.pop()
                data.append(valobj.GetTemplateArgumentType(n))
            elif sel == sel_get_synthetic_value:
                data.append(data.pop().GetSyntheticValue())
            elif sel == sel_get_non_synthetic_value:
                data.append(data.pop().GetNonSyntheticValue())
            elif sel == sel_get_value:
                data.append(data.pop().GetValue())
            elif sel == sel_get_value_as_unsigned:
                data.append(data.pop().GetValueAsUnsigned())
            elif sel == sel_get_value_as_signed:
                data.append(data.pop().GetValueAsSigned())
            elif sel == sel_get_value_as_address:
                data.append(data.pop().GetValueAsAddress())
            elif sel == sel_cast:
                sbtype = data.pop()
                valobj = data.pop()
                data.append(valobj.Cast(sbtype))
            elif sel == sel_clone:
                new_name = data.pop()
                valobj = data.pop()
                data.append(valobj.Clone(new_name))
            elif sel == sel_get_pointee_type:
                sbtype = data.pop()
                data.append(sbtype.GetPointeeType())
            elif sel == sel_get_byte_size:
                sbtype = data.pop()
                data.append(sbtype.GetByteSize())
            elif sel == sel_get_byte_stride:
                sbtype = data.pop()
                data.append(sbtype.GetByteStride())
            elif sel == sel_create_child_at_offset:
                sbtype = data.pop()
                offset = data.pop()
                name = data.pop()
                valobj = data.pop()
                data.append(valobj.CreateChildAtOffset(name, offset, sbtype))
            elif sel == sel_create_value_from_address:
                sbtype = data.pop()
                address = data.pop()
                name = data.pop()
                valobj = data.pop()
                data.append(valobj.CreateValueFromAddress(name, address, sbtype))
            elif sel == sel_strlen:
                s = data.pop()
                data.append(len(s) if s else 0)
            elif sel == sel_fmt:
                fmt = data.pop()
                n = count_fmt_params(fmt)
                # The first argument is the deepest on the stack.
                args = data[len(data) - n :]
                del data[len(data) - n :]
                data.append(formatv(fmt, args))
            else:
                print("not implemented: " + selector[sel])
                assert False

        # Dictionary operations.
        elif b == op_dict:
            data.append(dict())
        elif b == op_dict_set:
            value = data.pop()
            key = data.pop()
            d = data.pop()
            d[key] = value
            data.append(d)
        elif b == op_dict_get:
            key = data.pop()
            d = data.pop()
            data.append(d[key])
        elif b == op_dict_has:
            key = data.pop()
            d = data.pop()
            data.append(int(key in d))
    return data[-1]


################################################################################
# Python -> Bytecode Compiler
################################################################################

_BUILTINS = {
    "Cast": "@cast",
    "Clone": "@clone",
    "CreateChildAtOffset": "@create_child_at_offset",
    "CreateValueFromAddress": "@create_value_from_address",
    "GetByteSize": "@get_byte_size",
    "GetByteStride": "@get_byte_stride",
    "GetChildAtIndex": "@get_child_at_index",
    "GetChildMemberWithName": "@get_child_with_name",
    "GetIndexOfChildWithName": "@get_child_index",
    "GetNonSyntheticValue": "@get_non_synthetic_value",
    "GetNumChildren": "@get_num_children",
    "GetParent": "@get_parent",
    "GetPointeeType": "@get_pointee_type",
    "GetSummary": "@summary",
    "GetSyntheticValue": "@get_synthetic_value",
    "GetTemplateArgumentType": "@get_template_argument_type",
    "GetType": "@get_type",
    "GetValue": "@get_value",
    "GetValueAsAddress": "@get_value_as_address",
    "GetValueAsSigned": "@get_value_as_signed",
    "GetValueAsUnsigned": "@get_value_as_unsigned",
}

_BINOPS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    # The bytecode has only integer division, which truncates.
    ast.FloorDiv: "/",
    ast.Mod: "%",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
}

_COMPS = {
    ast.Eq: "=",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "=<",
    ast.Gt: ">",
    ast.GtE: ">=",
}

# Maps Python method names in a formatter class to their bytecode signatures.
_METHOD_SIGS = {
    "__init__": "@init",
    "update": "@update",
    "num_children": "@get_num_children",
    "get_child_index": "@get_child_index",
    "get_child_at_index": "@get_child_at_index",
    "get_value": "@get_value",
}


def _string_literal(s: str) -> str:
    """Quote a string as an assembly string literal."""
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class CompilerError(Exception):
    lineno: int

    def __init__(self, message, node: Union[ast.expr, ast.stmt]) -> None:
        super().__init__(message)
        self.lineno = node.lineno


class Compiler(ast.NodeVisitor):
    """
    Compile Python LLDB data formatters to LLDB formatter bytecode.

    This compiler is supports a limited subset of Python.

    # Supported Features

    * Top level functions implementing LLDB summary formatters
    * Top level classes implementing LLDB synthetic formatters
    * Partial support for the following, see below for more details:
      - Object attributes (properties)
      - Local variables
      - Function calls
    * Python language support
    [x] If statements (including else, elif and nested if)
    [x] Return statements
    [x] String, integer, float, boolean, and None literals
    [x] Binary comparisons
    [x] Unary operators (-, +, ~)
    [x] Boolean operators (and, or, not)
    [x] Math operations (+, -, *, //, %, <<, >>, &, |, ^)

    # Unsupported Features

        Note: that this is not exhaustive, refer to the list of supported
        features above.

    * For and while loops
    * Exceptions
    * User defined general purpose functions and classes
    * Lists, dicts, sets, and other container data types
    * Iterators, comprehensions, yield, etc
    * With statements
    * Imports of any modules

    # Variables

    The compiler supports two kinds of variables, local variables and attribute
    variables (properties).

    Attributes are stored in `self`, which in the version 2 ABI is a Dictionary
    owned by LLDB and passed as the first argument (data[0]) to every synthetic
    method. Attribute writes (`self.x = expr`) are lowered to `dict_set`, and
    attribute reads (`self.x`) are lowered to `dict_get`. Attributes can only
    be assigned to in __init__ and update, which matches the common case.

    Local variables (including method arguments) live on the data stack, above
    `self`. They are tracked, allowing the compiler to know their position in
    the stack. Local variable reads are then lowered to `pick` instructions.
    See the compiler's `locals` and `locals_base` attributes.

    # Functions

    Known functions are supported, a design that customizes the scope of what
    formatters can and can't do. The functions known to the compiler are called
    "selectors". The selectors are primarily SBValue API, although there are
    also general purpose selectors. Formatters can only call selectors, not user
    defined functions, and not SB methods that have not been defined as a
    selector.
    """

    # Names of locals in bottom-to-top stack order. locals[0] is the
    # oldest/deepest; locals[-1] is the most recently pushed.
    locals: list[str]

    # Stack index of locals[0]. In synthetic methods, data[0] holds `self`, so
    # locals start at 1. In top-level functions (summaries), locals start at 0.
    locals_base: int

    # Names of attrs known to be stored in `self`. Grows during __init__ and
    # update, which are compiled before the getter methods.
    attrs: set[str]

    # Bytecode signature of the method being compiled, or None for top-level
    # functions.
    current_sig: Optional[str]

    buffer: io.StringIO

    def __init__(self) -> None:
        self.locals = []
        self.locals_base = 0
        self.attrs = set()
        self.current_sig = None
        self.buffer = io.StringIO()

    def compile(self, source_file: str) -> str:
        with open(source_file) as f:
            root = ast.parse(f.read())
        self.visit(root)
        return self.buffer.getvalue()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # Compile methods in a fixed order so that attrs is fully populated
        # before getter methods are compiled.
        methods = {}
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                if item.name not in _METHOD_SIGS:
                    raise CompilerError(f"unsupported method: {item.name}", item)
                methods[item.name] = item

        self.attrs = set()

        if method := methods.get("__init__"):
            self._compile_method(method)
        else:
            # Without an @init, LLDB stores the value in self["valobj"].
            self.attrs.add("valobj")

        # update is compiled next, so that self.attrs holds all assigned attrs
        # before the getter methods are compiled.
        if method := methods.get("update"):
            self._compile_method(method)

        for method_name, method in methods.items():
            if method_name not in ("__init__", "update"):
                self._compile_method(method)

    def _compile_method(self, node: ast.FunctionDef) -> None:
        self.current_sig = _METHOD_SIGS[node.name]

        return_type = node.returns.id if isinstance(node.returns, ast.Name) else None
        if node.name == "update" and return_type != "bool":
            raise CompilerError(
                "update must be declared to return bool: def update(self) -> bool:",
                node,
            )

        # Strip 'self' (and 'internal_dict' for __init__) from the arg list;
        # the remaining args become the initial locals.
        args = copy(node.args.args)
        args.pop(0)  # drop 'self'
        if node.name == "__init__":
            args.pop()  # drop trailing 'internal_dict'

        self.locals = [arg.arg for arg in args]
        self.locals_base = 1

        # Compile into a temporary buffer so the signature line can be
        # emitted first.
        saved_buffer = self.buffer
        self.buffer = io.StringIO()

        self._visit_each(node.body)

        method_output = self.buffer.getvalue()
        self.buffer = saved_buffer
        self._output(f"{self.current_sig}:")
        self._output(method_output)

        self.locals.clear()
        self.current_sig = None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        # Top-level function (not inside a class).
        self.current_sig = None
        self.attrs = set()
        self.locals = [arg.arg for arg in node.args.args]
        self.locals_base = 0
        self._visit_each(node.body)
        self.locals.clear()

    def visit_Compare(self, node: ast.Compare) -> None:
        self.visit(node.left)
        # XXX: Does not handle multiple comparisons, ex: `0 < x < 10`
        self.visit(node.comparators[0])
        self._output(_COMPS[type(node.ops[0])])

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)

        self._output("{")
        self._visit_each(node.body)
        if node.orelse:
            self._output("} {")
            self._visit_each(node.orelse)
            self._output("} ifelse")
        else:
            self._output("} if")

    def visit_Return(self, node: ast.Return) -> None:
        if node.value:
            self.visit(node.value)
        self._output("return")

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        """
        Compile `and` / `or` with short-circuit evaluation. The result is
        normalized to 0 or 1 (rather than one of the operands, as in Python).

            a and b  =>  a { b 0 != } { 0 } ifelse
            a or b   =>  a { 1 } { b 0 != } ifelse
        """
        if isinstance(node.op, ast.And):
            prefix = "{"
            suffix = "} { 0 } ifelse"
        elif isinstance(node.op, ast.Or):
            prefix = "{ 1 } {"
            suffix = "} ifelse"
        else:
            raise CompilerError(
                f"unknown boolean operator: {type(node.op).__name__}", node
            )

        # Each operand but the last opens a nested ifelse, which is closed after
        # the last operand.
        *operands, last = node.values
        for value in operands:
            self.visit(value)
            self._output(prefix)
        self.visit(last)
        self._output("0 !=")
        for _ in operands:
            self._output(suffix)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if op := _BINOPS.get(type(node.op)):
            self.visit(node.left)
            self.visit(node.right)
            self._output(op)
        else:
            raise CompilerError(
                f"unsupported binary operator: {type(node.op).__name__}", node
            )

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        operand = node.operand
        if isinstance(node.op, ast.USub):
            # Fold negative integer literals.
            if (
                isinstance(operand, ast.Constant)
                and isinstance(operand.value, int)
                and not isinstance(operand.value, bool)
            ):
                self._output(-operand.value)
                return
            self._output(0)
            self.visit(operand)
            self._output("-")
        elif isinstance(node.op, ast.UAdd):
            self.visit(operand)
        elif isinstance(node.op, ast.Invert):
            self.visit(operand)
            self._output("~")
        elif isinstance(node.op, ast.Not):
            # Logical not; the bytecode `~` is a bitwise not.
            self.visit(operand)
            self._output("0 =")
        else:
            raise CompilerError("unsupported unary operator", node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self._output(_string_literal(node.value))
        elif isinstance(node.value, bool):
            self._output(int(node.value))
        elif node.value is None:
            self._output("null")
        else:
            self._output(node.value)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        """
        f-strings are compiled to @fmt, which formats using llvm::formatv. The
        formatted values are pushed in order, followed by the format string.
        """

        fmt = ""
        for child in node.values:
            if isinstance(child, ast.Constant):
                string = str(child.value)
                # formatv escapes a literal "{" as "{{". A "}" is a literal as is.
                fmt += string.replace("{", "{{")
            else:
                self.visit(child)
                fmt += "{}"

        self._output(_string_literal(fmt))
        self._output("@fmt call")

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        if node.conversion != -1:
            raise CompilerError("unsupported format conversion", node)
        if node.format_spec:
            raise CompilerError("unsupported format spec", node)
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute):
            receiver = func.value
            method = func.attr
            # self is not a valid call receiver.
            if isinstance(receiver, ast.Name) and receiver.id == "self":
                raise CompilerError(
                    "self is not a valid call receiver; use self.attr to read an attribute",
                    node,
                )
            if selector := _BUILTINS.get(method):
                self.visit(receiver)
                self._visit_each(node.args)
                self._output(f"{selector} call")
                return
            raise CompilerError(f"unsupported method: {method}", node)

        if isinstance(func, ast.Name):
            raise CompilerError(f"unsupported function: {func.id}", node)

        raise CompilerError("unsupported function call expression", node)

    def visit_Assign(self, node: ast.Assign) -> None:
        target = node.targets[0]

        # Handle self.attr = expr (attribute assignment).
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            if self.current_sig not in ("@init", "@update"):
                raise CompilerError(
                    "attribute assignment is only allowed in __init__ and update",
                    node,
                )

            # self[attr] = value
            attr = target.attr
            self._output("0 pick")
            self._output(f'"{attr}"')
            self.visit(node.value)
            self._output("dict_set")
            self.attrs.add(attr)
            return

        # Handle local variable assignment.
        if isinstance(target, ast.Name):
            names = [target]
        elif isinstance(target, ast.Tuple):
            names = cast(list[ast.Name], target.elts)
        else:
            raise CompilerError("unsupported assignment target", node)

        # Visit RHS, leaving its value on the stack.
        self.visit(node.value)

        # Forget any previous bindings of these names.
        # Their values are orphaned on the stack.
        for name in names:
            idx = self._local_index(name)
            if idx is not None:
                self.locals[idx] = ""

        self.locals.extend(x.id for x in names)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Only self.attr reads are supported here.
        if not (isinstance(node.value, ast.Name) and node.value.id == "self"):
            raise CompilerError(
                "unsupported attribute access (only self.attr is supported)", node
            )
        if node.attr not in self.attrs:
            raise CompilerError(f"unknown attribute: {node.attr}", node)
        # self[attr]
        self._output("0 pick")
        self._output(f'"{node.attr}"')
        self._output("dict_get")

    def visit_Name(self, node: ast.Name) -> None:
        idx = self._local_index(node)
        if idx is None:
            raise CompilerError(f"unknown local variable: {node.id}", node)
        self._output(f"{idx} pick")  # "# {node.id}"

    def _visit_each(self, nodes: Sequence[ast.AST]) -> None:
        for child in nodes:
            self.visit(child)

    def _local_index(self, name: ast.Name) -> Optional[int]:
        try:
            return self.locals_base + self.locals.index(name.id)
        except ValueError:
            return None

    def _output(self, x: Any) -> None:
        print(x, file=self.buffer)


################################################################################
# Helper functions.
################################################################################


def _to_uleb(value: int) -> bytes:
    """Encode an integer to ULEB128 bytes."""
    if value < 0:
        raise ValueError(f"negative number cannot be encoded to ULEB128: {value}")

    result = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value != 0:
            byte |= 0x80
        result.append(byte)
        if value == 0:
            break

    return bytes(result)


def _to_sleb(value: int) -> bytes:
    """Encode an integer to SLEB128 bytes."""
    result = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        done = (value == 0 and not byte & 0x40) or (value == -1 and byte & 0x40)
        result.append(byte if done else byte | 0x80)
        if done:
            return bytes(result)


def _from_sleb(next_byte: Callable[[], int]) -> int:
    """Decode a SLEB128 integer, fetching bytes with next_byte."""
    result = 0
    shift = 0
    while True:
        byte = next_byte()
        result |= (byte & 0x7F) << shift
        shift += 7
        if not (byte & 0x80):
            if byte & 0x40:
                result -= 1 << shift
            return result


def _from_uleb(stream: BinaryIO) -> int:
    """Decode a ULEB128 integer by reading bytes from the stream."""
    result = 0
    shift = 0
    while True:
        byte = stream.read(1)[0]
        result |= (byte & 0x7F) << shift
        shift += 7
        if not (byte & 0x80):
            break

    return result


def _to_byte(n: int) -> bytes:
    return n.to_bytes(1, "big")


def _main():
    import argparse

    parser = argparse.ArgumentParser(
        description="""
    Assembler, disassembler, and interpreter for LLDB dataformatter bytecode.
    See https://lldb.llvm.org/resources/formatterbytecode.html for more details.
    """
    )
    parser.add_argument("input", help="input file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "-c",
        "--compile",
        action="store_true",
        help="compile a Python LLDB data formatter into LLDB formatter bytecode",
    )
    mode.add_argument(
        "-a",
        "--assemble",
        action="store_true",
        help="assemble assembly into bytecode",
    )
    mode.add_argument(
        "-d",
        "--disassemble",
        action="store_true",
        help="disassemble bytecode",
    )
    parser.add_argument("-n", "--type-name", help="source type of formatter")
    parser.add_argument(
        "--category",
        default="",
        help='category to add the formatter to (default: "default")',
    )
    parser.add_argument(
        "-o",
        "--output",
        help="output file (required for --assemble)",
    )
    parser.add_argument(
        "--append", action="store_true", help="append to existing output file"
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=("binary", "c", "swift"),
        default="binary",
        help="output file format",
    )
    parser.add_argument("-t", "--test", action="store_true", help="run unit tests")

    args = parser.parse_args()

    if args.append and not args.compile:
        parser.error("--append is valid only with --compile")

    if args.compile:
        if not args.type_name:
            parser.error("--type-name is required with --compile")
        if not args.output:
            parser.error("--output is required with --compile")
        compiler = Compiler()
        try:
            assembly = compiler.compile(args.input)
        except CompilerError as e:
            print(f"{args.input}:{e.lineno}: {e}", file=sys.stderr)
            return

        section = assemble_file(
            args.type_name, io.StringIO(assembly), category=args.category
        )
        if args.format == "binary":
            with open(args.output, "wb") as output:
                section.write_binary(output)
        else:
            mode = "a" if args.append else "w"
            with open(args.output, mode) as output:
                section.write_source(output, language=args.format)
    elif args.assemble:
        if not args.type_name:
            parser.error("--type-name is required with --assemble")
        if not args.output:
            parser.error("--output is required with --assemble")
        with open(args.input) as input:
            section = assemble_file(args.type_name, input, category=args.category)
        if args.format == "binary":
            with open(args.output, "wb") as output:
                section.write_binary(output)
        else:
            with open(args.output, "w") as output:
                section.write_source(output, language=args.format)
    elif args.disassemble:
        if args.output:
            with (
                open(args.input, "rb") as input,
                open(args.output, "w") as output,
            ):
                disassemble_file(input, output)
        else:
            with open(args.input, "rb") as input:
                disassemble_file(input, sys.stdout)


if __name__ == "__main__":
    if not ("-t" in sys.argv or "--test" in sys.argv):
        _main()
        sys.exit()

    ############################################################################
    # Tests.
    ############################################################################
    import itertools
    import tempfile
    import unittest

    class TestAssembler(unittest.TestCase):

        def test_assemble(self):
            self.assertEqual(assemble("1u dup").hex(), "200101")
            self.assertEqual(assemble('"1u dup"').hex(), "2206317520647570")
            self.assertEqual(assemble("16 < { dup } if").hex(), "24105210010111")
            self.assertEqual(assemble('{ { " } " } }').hex(), "100710052203207d20")

            def roundtrip(asm):
                self.assertEqual(disassemble(assemble(asm))[0], asm)

            roundtrip("1u dup")
            roundtrip("16 < { dup } if")
            roundtrip('{ { " } " } }')

            # String specific checks.
            roundtrip('1u "2u 3u"')
            roundtrip('"a  b"')
            roundtrip('"a \\" b"')

            # Null literal.
            roundtrip("null")
            self.assertEqual(interpret(assemble("null is_null"), [], []), 1)
            self.assertIsNone(interpret(assemble("null"), [], []))

            self.assertEqual(interpret(assemble("1 1 +"), [], []), 2)
            self.assertEqual(interpret(assemble("2 1 1 + *"), [], []), 4)
            self.assertEqual(
                interpret(assemble('2 1 > { "yes" } { "no" } ifelse'), [], []), "yes"
            )

        def test_fmt(self):
            def fmt(asm):
                return interpret(assemble(f"{asm} @fmt call"), [], [])

            # Arguments are in stack order, the first is the deepest.
            self.assertEqual(fmt('1 2 "{}-{}"'), "1-2")
            self.assertEqual(fmt('"no args"'), "no args")
            # Like llvm::formatv, "{{" is a literal "{", and "}" is a literal.
            self.assertEqual(fmt('1 "{{{}}"'), "{1}")
            self.assertEqual(count_fmt_params("{} {}"), 2)
            self.assertEqual(count_fmt_params("{{}"), 0)
            self.assertEqual(formatv("{}{}", ["a", "b"]), "ab")
            self.assertEqual(formatv("{{{}}", [1]), "{1}")
            # A "}" outside of a replacement is always a literal, even if it
            # follows a replacement, or another "}". Unlike "{{", "}}" is not an
            # escape. This differs from Python's str.format.
            self.assertEqual(formatv("}", []), "}")
            self.assertEqual(formatv("{}}", ["A"]), "A}")
            self.assertEqual(formatv("}}", []), "}}")

            # Adjacent literals, including escaped braces, are merged.
            self.assertEqual(_parse_fmt(""), [])
            self.assertEqual(_parse_fmt("abc"), ["abc"])
            self.assertEqual(_parse_fmt("a{{b}c"), ["a{b}c"])
            self.assertEqual(_parse_fmt("{}"), [0])
            self.assertEqual(
                _parse_fmt("x={}, {{y}}={}!"), ["x=", 0, ", {y}}=", 1, "!"]
            )
            self.assertEqual(_parse_fmt("{}{}"), [0, 1])
            self.assertEqual(_parse_fmt("}"), ["}"])
            self.assertEqual(_parse_fmt("{}}"), [0, "}"])

            # Layouts and options are accepted, but ignored.
            self.assertEqual(formatv("[{,8}]", ["ab"]), "[ab]")
            self.assertEqual(formatv("[{,*=8:x}]", ["ab"]), "[ab]")
            self.assertEqual(formatv("[{:a:b,c}]", ["ab"]), "[ab]")
            self.assertEqual(_parse_fmt("{}{,8}{:x}"), [0, 1, 2])

            # Explicit indexes and malformed replacements are errors.
            bad = ["{0}", "ab{1,8}", "{x}", "{", "{{{", "{,8", "{:x", "{,a{}", "{:a{}"]
            for fmt_string in bad:
                with self.assertRaisesRegex(ValueError, "invalid replacement"):
                    _parse_fmt(fmt_string)
            with self.assertRaisesRegex(ValueError, "at offset 2"):
                _parse_fmt("ab{1,8}")

        def test_assemble_file(self):
            def run_assemble(type_name, asm):
                out = io.BytesIO()
                section = assemble_file(type_name, io.StringIO(asm))
                section.write_binary(out)
                out.seek(0)
                return out

            def run_disassemble(binary):
                out = io.StringIO()
                disassemble_file(binary, out)
                out.seek(0)
                return out

            # assemble -> disassemble -> assemble round-trip: binary is identical.
            asm = "@summary: dup @get_value_as_unsigned call return\n@get_num_children: drop 5u return"
            binary1 = run_assemble("MyType", asm)
            dis = run_disassemble(binary1)
            binary2 = run_assemble("MyType", dis.read())
            self.assertEqual(binary1.getvalue(), binary2.getvalue())

            # disassemble -> assemble -> disassemble round-trip: text is identical.
            dis2 = run_disassemble(binary2)
            self.assertEqual(dis.getvalue(), dis2.getvalue())

            # disassemble output contains expected signatures.
            self.assertIn("@summary:", dis.getvalue())
            self.assertIn("@get_num_children:", dis.getvalue())

            # Duplicate signature is an error.
            with self.assertRaises(ValueError):
                run_assemble("MyType", "@summary: 1u return\n@summary: 2u return")

        def test_write_source(self):
            # Use the Account example from main.cpp as a reference, whose
            # exact byte values are known.
            section = BytecodeSection(
                type_name="Account",
                flags=0,
                signatures=[
                    ("get_num_children", bytes([0x20, 0x01])),
                    ("get_child_at_index", bytes([0x02, 0x20, 0x00, 0x23, 0x11, 0x60])),
                ],
            )
            out = io.StringIO()
            section.write_source(out, language="c")
            src = out.getvalue()

            self.assertIn("__attribute__((used, section(FORMATTER_SECTION)))", src)
            self.assertIn("unsigned char _Account_formatter[] =", src)
            self.assertIn('// version\n    "\\x03"', src)  # version
            self.assertIn('"\\x16"', src)  # record size (22)
            self.assertIn('"\\x07"', src)  # type name size (7)
            self.assertIn('"Account"', src)  # type name
            self.assertIn('// category size\n    "\\x00"', src)  # no category
            self.assertNotIn("// category\n", src)
            self.assertIn('"\\x00"', src)  # flags
            self.assertIn('"\\x02"', src)  # sig_get_num_children
            self.assertIn('"\\x20\\x01"', src)  # program
            self.assertIn('"\\x04"', src)  # sig_get_child_at_index
            self.assertIn('"\\x06"', src)  # program size
            self.assertIn('"\\x02\\x20\\x00\\x23\\x11\\x60"', src)  # program
            self.assertIn("// version", src)
            self.assertIn("// type name", src)
            self.assertIn("// program", src)
            # Semicolon terminates the array initializer.
            self.assertEqual(src.count(";"), 1)

            # Non-identifier characters in the type name are replaced with '_'.
            out2 = io.StringIO()
            BytecodeSection("std::vector<int>", 0, []).write_source(out2, language="c")
            self.assertIn("_std__vector_int__formatter[] =", out2.getvalue())

            # Flags are ULEB128 encoded to allow values wider than 7 bits.
            flags = 1 << 10
            wide = BytecodeSection("T", flags, [("summary", bytes([0x13]))])
            out3 = io.StringIO()
            wide.write_source(out3, language="c")
            expected = "".join(f"\\x{b:02x}" for b in _to_uleb(flags))
            self.assertIn(f'"{expected}"', out3.getvalue())
            binary = io.BytesIO()
            wide.write_binary(binary)
            binary.seek(0)
            dis = io.StringIO()
            disassemble_file(binary, dis)
            self.assertEqual(dis.getvalue(), "@summary: return\n")

            # The category name follows the type name.
            categorized = BytecodeSection(
                "T", 0, [("summary", bytes([0x13]))], category="mylib"
            )
            out4 = io.StringIO()
            categorized.write_source(out4, language="c")
            self.assertIn('// category size\n    "\\x05"', out4.getvalue())
            self.assertIn('// category\n    "mylib"', out4.getvalue())
            binary = io.BytesIO()
            categorized.write_binary(binary)
            self.assertEqual(
                binary.getvalue(),
                bytes([3, 12, 1])
                + b"T"
                + bytes([5])
                + b"mylib"
                + bytes([0, 0, 1, 0x13]),
            )
            binary.seek(0)
            dis = io.StringIO()
            disassemble_file(binary, dis)
            self.assertEqual(dis.getvalue(), "@summary: return\n")

    class TestCompiler(unittest.TestCase):
        class FakeValue:
            """A minimal stand-in for SBValue."""

            def __init__(self, value=0, children=None):
                self.value = value
                self.children = children or {}

            def GetChildMemberWithName(self, name):
                return self.children[name]

            def GetChildAtIndex(self, idx):
                return list(self.children.values())[idx]

            def GetSyntheticValue(self):
                return self

            def GetValueAsUnsigned(self):
                return self.value

        def compile_methods(self, source):
            with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
                f.write(textwrap.dedent(source))
                f.flush()
                assembly = Compiler().compile(f.name)
            section = assemble_file("T", io.StringIO(assembly))
            return dict(section.signatures)

        def test_synthetic(self):
            methods = self.compile_methods(
                """
                import lldb

                class Synthetic:
                    def __init__(self, valobj, _):
                        self.valobj = valobj

                    def update(self) -> bool:
                        self.storage = self.valobj.GetChildMemberWithName("_storage")
                        self.count = self.valobj.GetChildMemberWithName(
                            "_count"
                        ).GetValueAsUnsigned()
                        return True

                    def num_children(self):
                        return self.count

                    def get_child_at_index(self, idx):
                        if idx < self.count:
                            return self.storage.GetChildAtIndex(idx)
                        return None
                """
            )

            FakeValue = self.FakeValue
            a, b = FakeValue(10), FakeValue(20)
            valobj = FakeValue(
                children={
                    "_storage": FakeValue(children={"a": a, "b": b}),
                    "_count": FakeValue(2),
                }
            )

            # Without @init, LLDB stores the value in self["valobj"].
            self_dict = {"valobj": valobj}
            self.assertEqual(interpret(methods["update"], [], [self_dict]), 1)
            self.assertEqual(self_dict["count"], 2)
            self.assertEqual(interpret(methods["get_num_children"], [], [self_dict]), 2)
            self.assertIs(
                interpret(methods["get_child_at_index"], [], [self_dict, 1]), b
            )
            self.assertIsNone(
                interpret(methods["get_child_at_index"], [], [self_dict, 2])
            )

        def test_init(self):
            methods = self.compile_methods(
                """
                class Synthetic:
                    def __init__(self, valobj, _):
                        self.storage = valobj.GetChildMemberWithName("_storage")

                    def update(self) -> bool:
                        size = self.storage.GetValueAsUnsigned()
                        self.size = size
                        return False

                    def num_children(self):
                        return self.size
                """
            )
            storage = self.FakeValue(3)
            valobj = self.FakeValue(children={"_storage": storage})
            self_dict = {}
            interpret(methods["init"], [], [self_dict, valobj])
            self.assertIs(self_dict["storage"], storage)
            self.assertEqual(interpret(methods["update"], [], [self_dict]), 0)
            self.assertEqual(interpret(methods["get_num_children"], [], [self_dict]), 3)

        def test_unary(self):
            methods = self.compile_methods(
                """
                class Synthetic:
                    def get_child_index(self, name):
                        return -1

                    def num_children(self):
                        return -(-5) + ~0 + +1
                """
            )
            self.assertEqual(interpret(methods["get_child_index"], [], [{}, "x"]), -1)
            self.assertEqual(interpret(methods["get_num_children"], [], [{}]), 5)

        def test_byte_stride(self):
            methods = self.compile_methods(
                """
                class Synthetic:
                    def __init__(self, valobj, _):
                        self.valobj = valobj

                    def num_children(self):
                        return self.valobj.GetType().GetByteStride()
                """
            )

            class FakeType:
                def GetByteStride(self):
                    return 8

            class FakeTypedValue:
                def GetType(self):
                    return FakeType()

            self_dict = {}
            interpret(methods["init"], [], [self_dict, FakeTypedValue()])
            self.assertEqual(interpret(methods["get_num_children"], [], [self_dict]), 8)

        def test_boolean(self):
            def run(expr, *args, valobj=None):
                methods = self.compile_methods(
                    f"""
                    class Synthetic:
                        def get_child_index(self, a, b, c):
                            return {expr}
                    """
                )
                data = [{"valobj": valobj}, *args]
                return interpret(methods["get_child_index"], [], data)

            # The result is normalized to 0 or 1, unlike Python's operands.
            exprs = [
                "a and b",
                "a or b",
                "not a",
                "a and b and c",
                "a or b or c",
                "a and b or c",
                "a or b and c",
                "not (a or b)",
                "a > 0 and b > 0 or a == 5",
            ]
            for a, b, c in itertools.product((0, 1, 2, 5), repeat=3):
                for expr in exprs:
                    self.assertEqual(
                        run(expr, a, b, c), int(bool(eval(expr))), (expr, a, b, c)
                    )

            # The bytecode `~` is bitwise, `not` is logical.
            self.assertEqual(run("not a", 1, 0, 0), 0)
            self.assertEqual(run("~a", 1, 0, 0), -2)

            # The right operand is not evaluated if the left decides the result.
            # A valobj of None would raise if it were evaluated.
            self.assertEqual(run("a and self.valobj.GetValueAsUnsigned()", 0, 0, 0), 0)
            self.assertEqual(run("a or self.valobj.GetValueAsUnsigned()", 1, 0, 0), 1)
            with self.assertRaises(AttributeError):
                run("a and self.valobj.GetValueAsUnsigned()", 1, 0, 0)

        def test_fstring(self):
            def compile_fstring(expr):
                methods = self.compile_methods(
                    f"""
                    class Synthetic:
                        def get_child_index(self, name):
                            return {expr}
                    """
                )
                return methods["get_child_index"]

            def run(expr, name="x", valobj=None):
                self_dict = {"valobj": valobj or self.FakeValue(42)}
                return interpret(compile_fstring(expr), [], [self_dict, name])

            # Only the formatted values are pushed, followed by the format string.
            self.assertEqual(
                compile_fstring('f"a{name}b"'),
                assemble('1 pick "a{}b" @fmt call return'),
            )
            self.assertEqual(run('f"a{name}b"'), "axb")

            # Multiple values, including attributes and selector calls.
            self.assertEqual(
                run('f"{name}: {self.valobj.GetValueAsUnsigned()}"'), "x: 42"
            )
            self.assertEqual(run('f"{name}{name}"'), "xx")

            # An f-string without replacements.
            self.assertEqual(run('f"plain"'), "plain")

            # Literal braces are escaped for formatv.
            self.assertEqual(
                compile_fstring('f"{{{name}}}"'),
                assemble('1 pick "{{{}}" @fmt call return'),
            )
            self.assertEqual(run('f"{{{name}}}"'), "{x}")
            # The f-string escape "}}" is a literal "}", which formatv
            # doesn't escape.
            self.assertEqual(
                compile_fstring('f"{name}}}"'),
                assemble('1 pick "{}}" @fmt call return'),
            )
            self.assertEqual(run('f"{name}}}"'), "x}")
            self.assertEqual(run('f"}}"'), "}")

            # Quotes and backslashes are escaped in the assembly.
            self.assertEqual(run(r"""f'"{name}"\\'"""), '"x"\\')
            self.assertEqual(run(r"""'say "hi"'"""), 'say "hi"')

            # Conversions and format specs are not supported.
            with self.assertRaisesRegex(CompilerError, "unsupported format conversion"):
                compile_fstring('f"{name!r}"')
            with self.assertRaisesRegex(CompilerError, "unsupported format spec"):
                compile_fstring('f"{name:>8}"')

        def test_errors(self):
            with self.assertRaisesRegex(CompilerError, "unknown attribute: missing"):
                self.compile_methods(
                    """
                    class Synthetic:
                        def num_children(self):
                            return self.missing
                    """
                )
            with self.assertRaisesRegex(CompilerError, "only allowed in __init__"):
                self.compile_methods(
                    """
                    class Synthetic:
                        def num_children(self):
                            self.count = 1
                            return 1
                    """
                )
            with self.assertRaisesRegex(CompilerError, "unsupported binary operator"):
                self.compile_methods(
                    """
                    class Synthetic:
                        def num_children(self):
                            return 1 / 2
                    """
                )

    unittest.main(argv=[__file__])
