import re
import subprocess
import sys


compiler = sys.argv[1:-1]
source = sys.argv[-1]


def compile_source(flags, variant=None, standard="c++17"):
    command = compiler + [
        "-triple", "x86_64-unknown-linux-gnu",
        "-std=" + standard, "-emit-llvm", source, "-o", "-",
    ] + flags
    if variant:
        command.append("-D" + variant)
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result


def compile_ir(flags, variant=None, standard="c++17"):
    return compile_source(flags, variant, standard).stdout


def table(ir, name):
    named = re.search(r"^!" + re.escape(name) + r" = !\{([^}]*)\}", ir, re.M)
    if not named:
        return {}
    nodes = {
        number: (symbol, int(value))
        for number, symbol, value in re.findall(
            r'^!(\d+) = !\{!"([^"]+)", !"[^"]*", i32 \d+, i32 (-?\d+), !"[^"]*"\}',
            ir, re.M,
        )
    }
    records = {}
    for number in re.findall(r"!(\d+)", named.group(1)):
        symbol, value = nodes[number]
        assert symbol not in records, (name, symbol)
        records[symbol] = value
    return records


full_flags = ["-fodr-check"]
type_flags = ["-fodr-type-check"]
full_name = "llvm.odrtab.full"
full = table(compile_ir(full_flags), full_name)
types = table(compile_ir(type_flags), "llvm.odrtab")
record = "_ZTS9OdrRecord"
enum = "_ZTS7OdrEnum"
function = "_Z12odr_functionv"
template_method = "_ZN11OdrTemplateIiE6methodEv"
macro_record = "_ZTS14OdrMacroRecord"
macro_function = "_Z18odr_macro_functionv"
static_reference = "_ZTS24OdrStaticMemberReference"
assert record in full and enum in full and function in full, full
assert template_method in full, full
assert macro_record in full and macro_function in full, full
assert set(types) == {record, enum, macro_record, static_reference}, types
assert not table(compile_ir([]), "llvm.odrtab")

for variant in ["FIELD_CHANGE", "METHOD_CHANGE", "STATIC_CHANGE",
                "STATIC_TYPE_CHANGE",
                "ALIAS_CHANGE", "CTOR_CHANGE", "DTOR_CHANGE"]:
    changed_full = table(compile_ir(full_flags, variant), full_name)
    changed_types = table(compile_ir(type_flags, variant), "llvm.odrtab")
    assert changed_full[record] != full[record], variant
    if variant == "FIELD_CHANGE":
        assert changed_types[record] != types[record], variant
    else:
        assert changed_types[record] == types[record], variant

changed_enum = table(compile_ir(full_flags, "ENUM_CHANGE"), full_name)
assert changed_enum[enum] != full[enum]
changed_type_enum = table(
    compile_ir(type_flags, "ENUM_CHANGE"), "llvm.odrtab",
)
assert changed_type_enum[enum] == types[enum]
for flags, name, baseline in [(full_flags, full_name, full),
                              (type_flags, "llvm.odrtab", types)]:
    changed = table(compile_ir(flags, "ENUM_TYPE_CHANGE"), name)
    assert changed[enum] != baseline[enum], changed
assert table(compile_ir(type_flags, standard="c++20"), "llvm.odrtab") == types
changed_function = table(
    compile_ir(full_flags, "FUNCTION_CHANGE"), full_name,
)
assert changed_function[function] != full[function]

changed_template = table(
    compile_ir(full_flags, "TEMPLATE_METHOD_CHANGE"), full_name,
)
# Instantiated methods must hash their origin instead of an empty input.
assert changed_template[template_method] != full[template_method]

for flags in [full_flags + type_flags, type_flags + full_flags]:
    assert table(compile_ir(flags), full_name) == full

# FullDefinition retains upstream macro profiling at the statement root, nested
# statements and declaration references. TypeLayout ignores all default
# member initializers, including their presence, regardless of macro origin.
assert table(compile_ir(full_flags, "SPELL_MACROS"), full_name) == full
assert table(compile_ir(type_flags, "SPELL_MACROS"), "llvm.odrtab") == types
for variant in ["MACRO_ROOT_CHANGE", "MACRO_NESTED_CHANGE", "MACRO_DECL_CHANGE",
                "LITERAL_INIT_CHANGE", "OMIT_INITIALIZERS"]:
    changed_full = table(compile_ir(full_flags, variant), full_name)
    assert changed_full[macro_record] != full[macro_record], variant
    assert table(compile_ir(type_flags, variant), "llvm.odrtab") == types, variant
    if variant == "MACRO_ROOT_CHANGE":
        assert changed_full[macro_function] != full[macro_function], variant

# Representation changes remain visible even when their inputs come from
# macros. Constant bitfield widths use their value in TypeLayout, while
# FullDefinition continues to distinguish equivalent expressions.
for variant in ["MACRO_FIELD_CHANGE", "BIT_WIDTH_CHANGE", "BIT_WIDTH_EXPR"]:
    changed_full = table(compile_ir(full_flags, variant), full_name)
    changed_types = table(compile_ir(type_flags, variant), "llvm.odrtab")
    assert changed_full[macro_record] != full[macro_record], variant
    if variant == "BIT_WIDTH_EXPR":
        assert changed_types == types, variant
    else:
        assert changed_types[macro_record] != types[macro_record], variant
