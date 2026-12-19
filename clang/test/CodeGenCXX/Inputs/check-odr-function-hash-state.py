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
            ir, re.M,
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
function = "_ZN8CacheBox6sampleIiEET_S1_"
assert table(text)[function] == table(pch)[function], "PCH hash differs"
assert table(text)[function] != table(changed)[function], "body change ignored"

method = "_ZN5Owner3runIiEEvPT_"
for ir in (early, late):
    assert re.search(r"^define\b[^\n]*@" + method + r"\(", ir, re.M), method
    records = table(ir)
    assert "_ZTS5Owner" in records, "type checking lost"
    assert method not in records, "unsupported out-of-line specialization"

function = "_ZN10DefaultBox6sampleIlEEii"
assert table(explicit)[function] == table(default)[function], "default use differs"
assert table(explicit)[function] != table(default_changed)[function], (
    "default argument change ignored"
)
