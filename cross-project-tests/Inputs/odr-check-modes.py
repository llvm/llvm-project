import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
clang, linker = sys.argv[2:]
counter = 0


def run(command, success=True):
    result = subprocess.run(command, text=True, capture_output=True)
    assert (result.returncode == 0) is success, (command, result.stderr)
    return result.stderr


def compile(name, source, flag, lto=None, standard="c++17"):
    path = root / (name + ".cpp")
    path.write_text(source)
    obj = root / (name + ".o")
    command = [
        clang,
        "--target=x86_64-unknown-linux-gnu",
        "-std=" + standard,
        "-c",
        str(path),
        "-o",
        str(obj),
        flag,
    ]
    if lto:
        command.append("-flto" if lto == "full" else "-flto=thin")
    run(command)
    return obj


def link(inputs, extra=(), success=True):
    global counter
    counter += 1
    path = root / ("link-" + str(counter))
    report = path.with_suffix(".json")
    output_mode = [] if "-r" in extra else ["-shared"]
    stderr = run(
        [
            linker,
            *output_mode,
            "--entry=0",
            "--odr-report=" + str(report),
            *map(str, inputs),
            "-o",
            str(path),
            *extra,
        ],
        success,
    )
    return path, json.loads(report.read_text()), stderr


def conflicts(report, expected, mode, whitelisted=False):
    assert {v["mangled"] for v in report["violations"]} == set(expected), report
    for violation in report["violations"]:
        assert violation["hash_mode"] == mode, report
        assert violation["whitelisted"] is whitelisted, report
        assert len(violation["hashes"]) == 2, report
        assert len({h["hash"] for h in violation["hashes"]}) == 2, report
        assert all(h["definitions"] for h in violation["hashes"]), report


def source_records(report):
    return sorted(
        (v["mangled"], v["hash_mode"], h["hash"], d["location"])
        for v in report["violations"]
        for h in v["hashes"]
        for d in h["definitions"]
    )


# Macro-expanded bit-field widths must not disappear from either hash mode.
for lto in [None, "full", "thin"]:
    for flag, mode in [
        ("-fodr-type-check", "TypeLayout"),
        ("-fodr-check", "FullDefinition"),
    ]:
        name = mode + "-" + str(lto)
        a = compile(
            name + "-8",
            "#define WIDTH 8\n" "struct Bits { unsigned a:WIDTH; char b; };\n",
            flag,
            lto,
        )
        b = compile(
            name + "-16",
            "#define WIDTH 16\n" "struct Bits { unsigned a:WIDTH; char b; };\n",
            flag,
            lto,
        )
        _, report, stderr = link([a, b], ["--odr-error"], success=False)
        conflicts(report, ["_ZTS4Bits"], mode)
        assert "error: ODR violation detected" in stderr, stderr

        baseline = root / (name + "-baseline.json")
        baseline.write_text(json.dumps(report))
        _, report, stderr = link(
            [a, b],
            ["--odr-error", "--fatal-warnings", "--odr-whitelist=" + str(baseline)],
        )
        conflicts(report, ["_ZTS4Bits"], mode, whitelisted=True)
        assert "ODR violation detected" not in stderr, stderr

# Remote revision e7d92c9385d5 ignores default member initializers and uses
# evaluated constant bit-field widths in TypeLayout. Verify that these
# properties survive native code generation, Full LTO and ThinLTO.
normalization_cases = [
    (
        "initializer-presence",
        "_ZTS4Init",
        "struct Init { int value = 1; };\n",
        "struct Init { int value; };\n",
        True,
    ),
    (
        "initializer-value",
        "_ZTS4Init",
        "struct Init { int value = 1; };\n",
        "struct Init { int value = 2; };\n",
        True,
    ),
    (
        "initializer-macro-value",
        "_ZTS4Init",
        "#define VALUE 1\nstruct Init { int value = VALUE; };\n",
        "#define VALUE 2\nstruct Init { int value = VALUE; };\n",
        True,
    ),
    (
        "initializer-macro-spelling",
        "_ZTS4Init",
        "struct Init { int value = 1; };\n",
        "#define VALUE 1\nstruct Init { int value = VALUE; };\n",
        False,
    ),
    (
        "width-expression",
        "_ZTS5Width",
        "struct Width { unsigned bits : 8; char tail; };\n",
        "struct Width { unsigned bits : 4 + 4; char tail; };\n",
        True,
    ),
    (
        "width-macro-spelling",
        "_ZTS5Width",
        "struct Width { unsigned bits : 8; char tail; };\n",
        "#define WIDTH 8\nstruct Width { unsigned bits : WIDTH; char tail; };\n",
        False,
    ),
]
for lto in [None, "full", "thin"]:
    for flag, mode in [
        ("-fodr-type-check", "TypeLayout"),
        ("-fodr-check", "FullDefinition"),
    ]:
        for case, symbol, first, second, full_conflict in normalization_cases:
            name = case + "-" + mode + "-" + str(lto)
            a = compile(name + "-a", first, flag, lto)
            b = compile(name + "-b", second, flag, lto)
            _, report, _ = link([a, b])
            if mode == "FullDefinition" and full_conflict:
                conflicts(report, [symbol], mode)
            else:
                assert not report["violations"], (case, mode, lto, report)

# Change only the method body in Record so its conflict tests class hashing.
# TypeLayout ignores that body and the enumerator value.
for lto in [None, "full", "thin"]:
    source = (
        "#define VALUE {value}\n"
        "struct Record {{ static int data; "
        "int field; int method() {{ return VALUE; }} }};\n"
        "enum Color {{ Green = VALUE }};\n"
        "inline int answer() {{ return VALUE; }}\n"
    )
    for flag, mode in [
        ("-fodr-type-check", "TypeLayout"),
        ("-fodr-check", "FullDefinition"),
    ]:
        name = "body-" + mode + "-" + str(lto)
        a = compile(name + "-a", source.format(value=1), flag, lto)
        b = compile(name + "-b", source.format(value=2), flag, lto)
        _, report, _ = link([a, b])
        if mode == "TypeLayout":
            assert report["symbols_checked"] == 2 and not report["violations"], report
        else:
            conflicts(report, ["_ZTS6Record", "_ZTS5Color", "_Z6answerv"], mode)
            for violation in report["violations"]:
                locations = [
                    Path(d["location"].rsplit(":", 1)[0]).stem
                    for h in violation["hashes"]
                    for d in h["definitions"]
                ]
                assert sorted(locations) == [a.stem, b.stem], report

# Keep complete comparison tables across repeated partial links; a whitelist
# at the first link must not delete records needed by the next link.
partial_source = "struct Partial { TYPE field; };\n"
for flag, mode in [
    ("-fodr-type-check", "TypeLayout"),
    ("-fodr-check", "FullDefinition"),
]:
    a = compile(mode + "-partial-a", partial_source.replace("TYPE", "int"), flag)
    b = compile(mode + "-partial-b", partial_source.replace("TYPE", "double"), flag)
    whitelist = root / (mode + "-partial.txt")
    whitelist.write_text("Partial\n")
    partial, report, _ = link(
        [a, b], ["-r", "--odr-error", "--odr-whitelist=" + str(whitelist)]
    )
    conflicts(report, ["_ZTS7Partial"], mode, whitelisted=True)
    original_records = source_records(report)
    partial2, report, _ = link([partial], ["-r"])
    conflicts(report, ["_ZTS7Partial"], mode)
    _, report, _ = link([partial2], ["--odr-error"], success=False)
    conflicts(report, ["_ZTS7Partial"], mode)
    assert source_records(report) == original_records

# Different hash modes never compare, but still warn about incomplete coverage.
member = compile("mixed-member", "struct Mixed { int field; };\n", "-fodr-type-check")
full = compile("mixed-full", "struct Mixed { double field; };\n", "-fodr-check")
_, report, stderr = link([member, full], ["--odr-error"])
assert not report["violations"], report
assert stderr.count("mixed ODR checker hash modes") == 1, stderr
partial, _, _ = link([member, full], ["-r"])
script = root / "merge.lds"
script.write_text("SECTIONS { renamed : { *(.llvm.odr) } }")
stderr = run(
    [linker, "-r", "-T", str(script), str(partial), "-o", str(root / "bad-merge")],
    success=False,
)
assert "cannot concatenate ODR tables" in stderr, stderr
full_other = compile(
    "mixed-full-other", "struct Mixed { int field; };\n", "-fodr-check"
)
_, report, stderr = link([partial, full_other])
conflicts(report, ["_ZTS5Mixed"], "FullDefinition")
assert stderr.count("mixed ODR checker hash modes") == 1, stderr
run(
    [
        linker,
        "-shared",
        str(member),
        str(full),
        "--fatal-warnings",
        "-o",
        str(root / "fatal-mixed"),
    ],
    success=False,
)

# Full LTO can merge metadata of both modes into a single backend object.
member_lto = compile(
    "mixed-member-lto", "struct Mixed { int field; };\n", "-fodr-type-check", "full"
)
full_lto = compile(
    "mixed-full-lto", "struct Mixed { double field; };\n", "-fodr-check", "full"
)
partial, report, stderr = link([member_lto, full_lto], ["-r"])
assert not report["violations"] and "mixed ODR checker hash modes" in stderr
_, report, _ = link([partial, full_other])
conflicts(report, ["_ZTS5Mixed"], "FullDefinition")

# Report a changed in-class member template once through its class, even
# when multiple specializations of the method are instantiated.
template_source = (
    "struct TemplateRecord { "
    "template<class T> int method(T) { return VALUE; } };\n"
    "int use() { return TemplateRecord{}.method(1) + "
    "TemplateRecord{}.method(1.0); }\n"
)
a = compile("template-a", template_source.replace("VALUE", "1"), "-fodr-check")
b = compile(
    "template-b",
    template_source.replace("VALUE", "2").replace("int use()", "int use_other()"),
    "-fodr-check",
)
_, report, _ = link([a, b])
conflicts(report, ["_ZTS14TemplateRecord"], "FullDefinition")

# Match the remote AST mangling entry point, including its C-linkage identity
# and first-record policy for variants sharing the same checker name.
for lto in [None, "full", "thin"]:
    a = compile(
        "extern-a-" + str(lto),
        'extern "C" inline int cfunc() { return 1; }\n',
        "-fodr-check",
        lto,
    )
    b = compile(
        "extern-b-" + str(lto),
        'extern "C" inline int cfunc() { return 2; }\n',
        "-fodr-check",
        lto,
    )
    _, report, _ = link([a, b])
    conflicts(report, ["_Z5cfunc"], "FullDefinition")
    baseline = root / ("extern-baseline-" + str(lto) + ".json")
    baseline.write_text(json.dumps(report))
    _, report, _ = link([a, b], ["--odr-error", "--odr-whitelist=" + str(baseline)])
    conflicts(report, ["_Z5cfunc"], "FullDefinition", whitelisted=True)

    variants = (
        '__attribute__((target("default"))) '
        "inline int variant(int x) { return x + DEFAULT_VALUE; }\n"
        '__attribute__((target("sse4.2"))) '
        "inline int variant(int x) { return x + SSE_VALUE; }\n"
    )
    a = compile(
        "variant-a-" + str(lto),
        variants.replace("DEFAULT_VALUE", "1").replace("SSE_VALUE", "2"),
        "-fodr-check",
        lto,
    )
    b = compile(
        "variant-b-" + str(lto),
        variants.replace("DEFAULT_VALUE", "1").replace("SSE_VALUE", "3"),
        "-fodr-check",
        lto,
    )
    _, report, _ = link([a, b])
    # A change confined to the later variant is outside the remote first-record
    # coverage. Keep this limitation explicit rather than implying all variants
    # are independently checked.
    assert not report["violations"] and report["symbols_checked"] == 1, report
    c = compile(
        "variant-c-" + str(lto),
        variants.replace("DEFAULT_VALUE", "4").replace("SSE_VALUE", "3"),
        "-fodr-check",
        lto,
    )
    _, report, _ = link([a, c])
    conflicts(report, ["_Z7varianti"], "FullDefinition")
