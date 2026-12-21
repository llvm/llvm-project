"""Check the ODR wire format independently of compiler hash generation."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
linker = sys.argv[2]
remote = len(sys.argv) > 3 and sys.argv[3] == "--remote-check-only"
results = []

CHECK, EMBED, MODE, COMPRESSED = 0x400000, 0x800000, 0x2000000, 0x800


def be32(value):
    return struct.pack(">I", value)


def body(value, identity=b"_ZTS1A", symbol=b""):
    filename = b"a.cc"
    return (
        be32(1)
        + be32(len(filename))
        + filename
        + be32(1)
        + be32(1)
        + be32(value)
        + be32(len(identity))
        + identity
        + be32(len(symbol))
        + symbol
    )


def elf(path, payload, flags, bits=64, endian="<", name=".llvm.odr"):
    """Emit a minimal ELF directly, covering all four ELF header variants."""
    is64 = bits == 64
    header_size, section_size = (64, 64) if is64 else (52, 40)
    strings = b"\0" + name.encode() + b"\0.shstrtab\0"
    data_offset = header_size
    strings_offset = data_offset + len(payload)
    section_offset = (strings_offset + len(strings) + 7) & ~7
    ident = b"\x7fELF" + bytes([2 if is64 else 1, 1 if endian == "<" else 2, 1])
    ident += bytes(9)
    machine = (62 if is64 else 3) if endian == "<" else (21 if is64 else 20)
    header_format = endian + ("HHIQQQIHHHHHH" if is64 else "HHIIIIIHHHHHH")
    header = ident + struct.pack(
        header_format,
        1,
        machine,
        1,
        0,
        0,
        section_offset,
        0,
        header_size,
        0,
        0,
        section_size,
        3,
        2,
    )
    section_format = endian + ("IIQQQQIIQQ" if is64 else "IIIIIIIIII")
    sections = bytes(section_size)
    sections += struct.pack(
        section_format, 1, 0x6FFF4C00, flags, 0, data_offset, len(payload), 0, 0, 1, 0
    )
    sections += struct.pack(
        section_format, len(name) + 2, 3, 0, 0, strings_offset, len(strings), 0, 0, 1, 0
    )
    path.write_bytes(
        header
        + payload
        + strings
        + bytes(section_offset - strings_offset - len(strings))
        + sections
    )
    return path


def compress(raw, bits, endian, size=None, method=1, reserved=0, alignment=1):
    size = len(raw) if size is None else size
    header = struct.pack(
        endian + ("IIQQ" if bits == 64 else "III"),
        *(
            [method, reserved, size, alignment]
            if bits == 64
            else [method, size, alignment]
        ),
    )
    return header + zlib.compress(raw)


def link(label, inputs, extra=(), success=True, warning=None, relocatable=True):
    report, output = root / (label + ".json"), root / (label + ".o")
    command = [
        linker,
        "-r" if relocatable else "--entry=0",
        "--odr-report=" + str(report),
        *map(str, inputs),
        "-o",
        str(output),
        *extra,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    (root / (label + ".log")).write_text(result.stdout + result.stderr)
    assert (result.returncode == 0) is success, (command, result.stderr)
    if warning:
        assert warning in result.stderr, (label, result.stderr)
    data = json.loads(report.read_text())
    results.append(
        {
            "case": label,
            "returncode": result.returncode,
            "symbols_checked": data["symbols_checked"],
            "conflicts": [
                (v["mangled"], v["hash_mode"], [h["hash"] for h in v["hashes"]])
                for v in data["violations"]
            ],
        }
    )
    return output, data, result.stderr


for bits in (32, 64):
    for endian in ("<", ">"):
        tag = str(bits) + ("le" if endian == "<" else "be")
        for mode in (MODE, 0):
            policy = "TypeLayout" if mode else "FullDefinition"
            label = tag + "-" + policy
            a = elf(root / (label + "-a.o"), body(17), CHECK | mode, bits, endian)
            b = elf(
                root / (label + "-b.o"),
                compress(body(34), bits, endian),
                CHECK | mode | COMPRESSED,
                bits,
                endian,
                "renamed-input",
            )
            partial, report, _ = link(label, [a, b])
            assert report["symbols_checked"] == 1
            assert len(report["violations"]) == 1
            assert report["violations"][0]["hash_mode"] == policy
            _, again, _ = link(label + "-again", [partial])
            assert again["violations"][0]["hashes"][0]["hash"] == "11"
            assert again["violations"][0]["hashes"][1]["hash"] == "22"
            script = root / (label + ".lds")
            script.write_text("SECTIONS { renamed_output : { *(.llvm.odr) } }")
            renamed, _, _ = link(label + "-rename", [partial], ["-T", str(script)])
            _, final, _ = link(label + "-renamed-again", [renamed])
            assert final["violations"][0]["hash_mode"] == policy

        good = elf(root / (tag + "-good.o"), body(17), CHECK | MODE, bits, endian)
        invalid = {
            "no-role": (body(34), 0, "invalid ODR role/mode flags"),
            "mode-without-check": (body(34), MODE, "invalid ODR role/mode flags"),
            "embed": (body(34), EMBED, "invalid ODR role/mode flags"),
            "combined": (body(34), CHECK | EMBED, "invalid ODR role/mode flags"),
            "alloc": (body(34), CHECK | MODE | 2, "incompatible section flags"),
            "header": (
                b"\0" * 3,
                CHECK | MODE | COMPRESSED,
                "truncated compression header",
            ),
            "compression-type": (
                compress(body(34), bits, endian, method=2),
                CHECK | MODE | COMPRESSED,
                "unsupported compression type",
            ),
            "alignment": (
                compress(body(34), bits, endian, alignment=3),
                CHECK | MODE | COMPRESSED,
                "invalid uncompressed alignment",
            ),
            "size": (
                compress(body(34), bits, endian, size=len(body(34)) + 1),
                CHECK | MODE | COMPRESSED,
                "bytes, expected",
            ),
            "overflow": (
                compress(body(34), bits, endian, size=536870913),
                CHECK | MODE | COMPRESSED,
                "byte limit",
            ),
            "compressed-junk": (
                compress(body(34), bits, endian) + b"\0",
                CHECK | MODE | COMPRESSED,
                "trailing compressed input",
            ),
            "two-streams": (
                compress(body(34), bits, endian) + zlib.compress(b""),
                CHECK | MODE | COMPRESSED,
                "trailing compressed input",
            ),
            "body-junk": (body(34) + b"\0", CHECK | MODE, "trailing byte(s)"),
            "truncated": (body(34)[:-1], CHECK | MODE, "truncated item record"),
        }
        if bits == 64:
            invalid["reserved"] = (
                compress(body(34), bits, endian, reserved=1),
                CHECK | MODE | COMPRESSED,
                "nonzero compression header reserved field",
            )
        if remote:
            # The internal implementation also supports embedding. Compare
            # only shared check-only behavior against that implementation.
            invalid.pop("embed")
            invalid.pop("combined")
        for case, (payload, flags, diagnostic) in invalid.items():
            bad = elf(root / (tag + "-" + case + ".o"), payload, flags, bits, endian)
            _, report, _ = link(tag + "-" + case, [good, bad], warning=diagnostic)
            assert report["symbols_checked"] == 1 and not report["violations"]

# Source filenames must survive compressed-buffer destruction and filename-map
# growth. Empty groups do not contribute definitions; repeated names keep their
# own lines. Check all locations and object names in both ordinary and -r links.
sources = [
    (f"source-{index:03d}-with-a-long-filename.cc", index + 1) for index in range(256)
]
sources.append((sources[0][0], 0xFFFFFFFF))


def grouped_body(value):
    raw = bytearray(be32(2 * len(sources)))
    identity = b"pooled_symbol"
    for filename, line in sources:
        empty = b"empty-group.cc"
        raw += be32(len(empty)) + empty + be32(0)
        encoded = filename.encode()
        raw += be32(len(encoded)) + encoded + be32(1)
        raw += be32(line) + be32(value) + be32(len(identity)) + identity + be32(0)
    return bytes(raw)


grouped = [
    elf(
        root / f"grouped-{value}.o",
        compress(grouped_body(value), 64, "<"),
        CHECK | MODE | COMPRESSED,
    )
    for value in (17, 34)
]
locations = [f"{filename}:{line}" for filename, line in sources]
for relocatable in (False, True):
    label = "grouped-partial" if relocatable else "grouped-ordinary"
    partial, report, diagnostic = link(label, grouped, relocatable=relocatable)
    assert report["symbols_checked"] == 1 and len(report["violations"]) == 1
    hashes = report["violations"][0]["hashes"]
    assert [entry["hash"] for entry in hashes] == ["11", "22"]
    for entry, path in zip(hashes, grouped):
        assert entry["definitions"] == [
            {"location": location, "file": str(path)} for location in locations
        ]
        assert f">>> defined in {locations[0]}\n               {path}" in diagnostic
    if relocatable:
        _, again, _ = link(label + "-again", [partial])
        for entry in again["violations"][0]["hashes"]:
            assert sorted(item["location"] for item in entry["definitions"]) == sorted(
                locations
            )
            assert all(item["file"] == str(partial) for item in entry["definitions"])

# The actual ELF symbol must survive -r separately from checking identity.
functions = [
    elf(
        root / ("function-" + str(value) + ".o"),
        body(value, b"_Z6c_name", b"c_name"),
        CHECK,
    )
    for value in (17, 34)
]
partial, report, _ = link("function-association", functions)
assert report["violations"][0]["mangled"] == "_Z6c_name"
data = partial.read_bytes()
offset = struct.unpack_from("<Q", data, 40)[0]
count = struct.unpack_from("<H", data, 60)[0]
for index in range(count):
    section = struct.unpack_from("<IIQQQQIIQQ", data, offset + index * 64)
    if section[1] != 0x6FFF4C00:
        continue
    payload = data[section[4] : section[4] + section[5]]
    if section[2] & COMPRESSED:
        payload = zlib.decompress(payload[24:])
    assert payload.count(b"_Z6c_name" + be32(6) + b"c_name") == 2
    break
else:
    raise AssertionError("partial link lost the ODR table")

if not remote:
    compressed, _, _ = link(
        "skip-double-compression", functions, ["--compress-sections=.llvm.odr=zlib"]
    )
    _, report, _ = link("compressed-again", [compressed])
    assert report["violations"][0]["mangled"] == "_Z6c_name"

# Report-open failures follow the linker's --noinhibit-exec severity policy.
good = root / "64le-good.o"
for forced in (False, True):
    command = [
        linker,
        "-r",
        str(good),
        "--odr-report=" + str(root),
        "-o",
        str(root / ("open-failure-" + str(forced) + ".o")),
    ]
    if forced:
        command.append("--noinhibit-exec")
    result = subprocess.run(command, capture_output=True, text=True)
    assert (result.returncode == 0) is forced, result.stderr
    assert "--odr-report=: cannot open" in result.stderr, result.stderr
    assert ("warning:" if forced else "error:") in result.stderr, result.stderr

if os.path.exists("/dev/full"):
    for forced in (False, True):
        command = [
            linker,
            "-r",
            str(good),
            "--odr-report=/dev/full",
            "-o",
            str(root / ("write-failure-" + str(forced) + ".o")),
        ]
        if forced:
            command.append("--noinhibit-exec")
        result = subprocess.run(command, capture_output=True, text=True)
        assert (result.returncode == 0) is forced, result.stderr
        assert "--odr-report=: cannot write" in result.stderr, result.stderr
        assert "LLVM ERROR" not in result.stderr, result.stderr

(root / "results.json").write_text(json.dumps(results, indent=2) + "\n")
print(str(len(results)) + " ODR transport cases passed")
