import pathlib
import re
import sys


def read_ir(path):
    return pathlib.Path(path).read_text()


def table(ir):
    named = re.search(r"^!llvm\.odrtab\.full = !\{([^}]*)\}", ir, re.M)
    assert named, "missing full ODR table"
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
        assert symbol not in records, symbol
        records[symbol] = value
    return records


text, pch, changed, early, late, explicit, default, default_changed = map(
    read_ir, sys.argv[1:]
)
cache_box = "_ZTS8CacheBox"
cache_method = "_ZN8CacheBox6sampleIiEET_S1_"
assert cache_method not in table(text), "member specialization compared directly"
assert table(text) == table(pch), "PCH hash differs"
assert table(text)[cache_box] != table(changed)[cache_box], "body change ignored"

owner = "_ZTS5Owner"
method = "_ZN5Owner3runIiEEvPT_"
owner_method = "c:@S@Owner@FT@>1#Trun#*t0.0#v#S"
for ir in (early, late):
    assert re.search(r"^define\b[^\n]*@" + method + r"\(", ir, re.M), method
    records = table(ir)
    assert owner in records, "type checking lost"
    assert method not in records, "member specialization compared directly"
    assert owner_method in records, "primary member template not collected"
assert (
    table(early)[owner_method] == table(late)[owner_method]
), "early/late template hash differs"

default_box = "_ZTS10DefaultBox"
default_method = "_ZN10DefaultBox6sampleIlEEii"
for ir in (explicit, default, default_changed):
    assert default_method not in table(ir), "member specialization compared directly"
assert (
    table(explicit)[default_box] == table(default)[default_box]
), "default use differs"
assert (
    table(explicit)[default_box] != table(default_changed)[default_box]
), "default argument change ignored"
