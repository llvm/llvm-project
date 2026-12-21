import pathlib
import re
import subprocess
import sys
import tempfile

compiler = sys.argv[1:-1]
source = sys.argv[-1]


def compile_source(flags, variant=None, standard="c++20", input_source=None):
    command = (
        compiler
        + [
            "-triple",
            "x86_64-unknown-linux-gnu",
            "-std=" + standard,
            "-emit-llvm",
            input_source or source,
            "-o",
            "-",
        ]
        + flags
    )
    if variant:
        command.append("-D" + variant)
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result


def compile_ir(flags, variant=None, standard="c++20", input_source=None):
    return compile_source(flags, variant, standard, input_source).stdout


def table(ir, name):
    named = re.search(r"^!" + re.escape(name) + r" = !\{([^}]*)\}", ir, re.M)
    if not named:
        return {}
    nodes = {
        number: (symbol, int(value))
        for number, symbol, value in re.findall(
            r'^!(\d+) = !\{!"([^"]+)", !"[^"]*", i32 \d+, i32 (-?\d+), !"[^"]*"\}',
            ir,
            re.M,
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
full17 = table(compile_ir(full_flags, standard="c++17"), full_name)
types = table(compile_ir(type_flags), "llvm.odrtab")
types17 = table(compile_ir(type_flags, standard="c++17"), "llvm.odrtab")
record = "_ZTS9OdrRecord"
enum = "_ZTS7OdrEnum"
function = "_Z12odr_functionv"
template_record = "_ZTS11OdrTemplateIT_E"
template_method = "_ZN11OdrTemplateIiE6methodEv"
primary = "c:@FT@>1#Todr_primary#t0.0#I#"
primary_overload = "c:@FT@>1#NIodr_primary#I#"
out_of_line = "c:@ST>1#T@OdrOutOfLine@F@method#I#"
immediate = "_Z13odr_immediatev"
macro_record = "_ZTS14OdrMacroRecord"
macro_function = "_Z18odr_macro_functionv"
holder = "_ZTS6Holder"
nested_enum = "_ZTSN6Holder4KindE"
anonymous_enums = {"_ZTS9EnumAlias", "_ZTSN6HolderUt_E"}
hidden_friend = "c:@FT@>1#Thidden#$@S@Holder#t0.0#I#"
deleted = "_Z16deleted_functionv"
assert record in full and enum in full and function in full, full
assert template_record in full and template_method not in full, full
assert all(
    name in full for name in [primary, primary_overload, out_of_line, immediate]
), full
assert macro_record in full and macro_function in full, full
assert holder in full and nested_enum in full and deleted not in full, full
assert immediate not in full17, full17
expected_types = {record, enum, macro_record, holder, nested_enum} | anonymous_enums
assert set(types) == expected_types, types
assert set(types17) == set(types), types17
assert not table(compile_ir([]), "llvm.odrtab")

for variant in [
    "FIELD_CHANGE",
    "METHOD_CHANGE",
    "STATIC_CHANGE",
    "ALIAS_CHANGE",
    "CTOR_CHANGE",
    "DTOR_CHANGE",
]:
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
    compile_ir(type_flags, "ENUM_CHANGE"),
    "llvm.odrtab",
)
assert changed_type_enum[enum] == types[enum]

# C++17 exercises text collection without the implicit C++20 AST reader.
changed_nested17 = table(
    compile_ir(full_flags, "NESTED_ENUM_CHANGE", "c++17"), full_name
)
for key in [nested_enum, hidden_friend, *anonymous_enums]:
    assert changed_nested17[key] != full17[key], key
assert changed_nested17[holder] == full17[holder]
assert (
    table(compile_ir(type_flags, "NESTED_ENUM_CHANGE", "c++17"), "llvm.odrtab")
    == types17
)
assert deleted not in table(compile_ir(full_flags, "DELETED_INLINE_CHANGE"), full_name)

changed_function = table(
    compile_ir(full_flags, "FUNCTION_CHANGE"),
    full_name,
)
assert changed_function[function] != full[function]
for name in [primary, out_of_line, immediate]:
    assert changed_function[name] != full[name], name
assert changed_function[primary_overload] == full[primary_overload]
assert changed_function["_ZTS12OdrOutOfLineIT_E"] == full["_ZTS12OdrOutOfLineIT_E"]

changed_template = table(
    compile_ir(full_flags, "TEMPLATE_METHOD_CHANGE"),
    full_name,
)
# In-class methods participate through the primary class definition.
assert changed_template[template_record] != full[template_record]

for flags in [full_flags + type_flags, type_flags + full_flags]:
    assert table(compile_ir(flags), full_name) == full

# FullDefinition retains upstream macro profiling at the statement root, nested
# statements and declaration references. TypeLayout ignores all default
# member initializers, including their presence, regardless of macro origin.
assert table(compile_ir(full_flags, "SPELL_MACROS"), full_name) == full
assert table(compile_ir(type_flags, "SPELL_MACROS"), "llvm.odrtab") == types
for variant in [
    "MACRO_ROOT_CHANGE",
    "MACRO_NESTED_CHANGE",
    "MACRO_DECL_CHANGE",
    "LITERAL_INIT_CHANGE",
    "OMIT_INITIALIZERS",
]:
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

with tempfile.TemporaryDirectory() as directory:
    base = compiler + ["-triple", "x86_64-unknown-linux-gnu", "-std=c++20"]
    directory = pathlib.Path(directory)
    consumer = directory / "consumer.cpp"
    probe = directory / "identity.cpp"

    def check_table(text):
        probe.write_text(text)
        return table(compile_ir(full_flags, input_source=probe), full_name)

    def load_ast(path, action):
        pcm = action == "-emit-module-interface"
        artifact = directory / ("OdrExport.pcm" if pcm else "input.pch")
        subprocess.run(
            base + [action, "-x", "c++", str(path), "-o", str(artifact)], check=True
        )
        consumer.write_text("import OdrExport;\n" if pcm else "")
        if pcm:
            return ["-fmodule-file=OdrExport=" + str(artifact)]
        return ["-include-pch", str(artifact)]

    # Unused definitions must survive a text/PCH round trip.
    load = load_ast(source, "-emit-pch")
    assert (
        table(compile_ir(full_flags + load, input_source=consumer), full_name) == full
    )
    assert (
        table(compile_ir(type_flags + load, input_source=consumer), "llvm.odrtab")
        == types
    )

    # Hashing only the concept name conflates A::C and B::C.
    concepts = (
        "namespace A {template<class T> concept C = sizeof(T)==4;}\n"
        "namespace B {template<class T> concept C = sizeof(T)==8;}\n"
    )
    a = "template<class T> requires A::C<T> int pick(T) {return 1;}\n"
    b = "template<class T> requires B::C<T> int pick(T) {return 2;}\n"
    assert (
        len(
            check_table(
                a.replace("A::C<T>", "(sizeof(T)==4)")
                + b.replace("B::C<T>", "(sizeof(T)==8)")
            )
        )
        == 2
    )
    original = check_table(concepts + a + b)
    assert len(original) == 2 and check_table(concepts + b + a) == original
    changed_source = concepts + a + b.replace("return 2", "return 3")
    changed = check_table(changed_source)
    assert original.keys() == changed.keys()
    assert sum(original[k] != changed[k] for k in original) == 1

    # An ordinary header PCH retains the real overload conflict.
    for text, expected in [(concepts + a + b, original), (changed_source, changed)]:
        probe.write_text(text)
        load = load_ast(probe, "-emit-pch")
        assert (
            table(compile_ir(full_flags + load, input_source=consumer), full_name)
            == expected
        )

    # A partial specialization cannot displace the primary template.
    forward = "template<class T> struct Box;\n"
    primary_box = "template<class T> struct Box {int x = 1;};\n"
    partial = "template<class T> requires (sizeof(T)==1) struct Box<T> {};\n"
    baseline = check_table(forward + primary_box + partial)
    assert len(baseline) == 1
    assert check_table(forward + partial + primary_box) == baseline
    updated = check_table(forward + partial + primary_box.replace("= 1", "= 2"))
    assert baseline.keys() == updated.keys() and baseline != updated

    module_source = directory / "interface.cpp"
    module_source.write_text(
        "export module OdrExport;\n"
        "export { struct Exported {int x;}; template<class T> int api(T) {return 2;} }\n"
        "template<class T> int local(T) {return 1;}\n"
    )
    modes = [(full_flags, full_name), (type_flags, "llvm.odrtab")]
    records = {
        name: table(compile_ir(flags, input_source=module_source), name)
        for flags, name in modes
    }
    exported = "_ZTSW9OdrExport8Exported"
    assert records["llvm.odrtab"].keys() == {exported}
    assert records[full_name].keys() == {
        exported,
        "c:@FT@>1#Tapi#t0.0#I#@module=OdrExport",
        "c:@FT@>1#Tlocal#t0.0#I#@module=OdrExport",
    }
    load = load_ast(module_source, "-emit-module-interface")
    for flags, name in modes:
        assert (
            table(compile_ir(flags + load, input_source=consumer), name)
            == records[name]
        )
    # Plain PCH lost the module ID; do not publish unqualified identities.
    load = load_ast(module_source, "-emit-pch")
    for flags, name in modes:
        assert not table(compile_ir(flags + load, input_source=consumer), name)

    # Partitions share their primary module; unrelated modules do not.
    for module in ["Left:A", "Left:B", "Right"]:
        records = check_table(
            f"export module {module};\n" "template<class T> int local(T) {return 1;}\n"
        )
        owner = module.partition(":")[0]
        assert records.keys() == {f"c:@FT@>1#Tlocal#t0.0#I#@module={owner}"}
