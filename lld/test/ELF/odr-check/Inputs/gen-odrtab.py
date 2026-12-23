#!/usr/bin/env python3
# Emit an assembly file carrying an uncompressed .odrtab section in the
# big-endian wire format parsed by lld's ObjFile::initializeSections:
#   u32 numfiles
#   repeat numfiles:
#     u32 filenamelen, bytes filename
#     u32 numitems
#     repeat numitems:
#       u32 line, u32 odrhash, u32 symlen, bytes symname
#
# Used by parallel-odrtab.s to build many object files, each with a large
# .odrtab (many distinct symbol names), which are then linked together with
# thread parallelism. Before the fix, parsing wrote into the shared
# SymbolTable::odrTab StringMap concurrently, so a RehashTable during
# insertion could double-free and crash the linker. This regression test
# links such inputs and expects a clean, deterministic result.
#
# usage: gen-odrtab.py <out.s> <fileidx> <nsyms> <mode>
#   mode=unique      distinct keys per file        -> no ODR violation
#   mode=shared_diff same keys, per-file hash       -> ODR violation
import sys


def be32(v):
    return bytes([(v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF])


def build(filename, items):
    buf = bytearray()
    buf += be32(1)  # numfiles
    fn = filename.encode()
    buf += be32(len(fn)) + fn
    buf += be32(len(items))  # numitems
    for line, odrhash, sym in items:
        s = sym.encode()
        buf += be32(line) + be32(odrhash) + be32(len(s)) + s + be32(len(s)) + s
    return bytes(buf)


def main():
    out, fileidx, nsyms, mode = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        sys.argv[4],
    )
    items = []
    for k in range(nsyms):
        if mode == "unique":
            # Distinct raw symbol names per file: many keys -> many rehashes.
            sym = "uniq_%d_%d" % (fileidx, k)
            items.append((k + 1, 0x1000 + k, sym))
        elif mode == "shared_diff":
            # Same names across files with a per-file hash: ODR violation. Use
            # raw (non-mangled) names so the reported text is deterministic.
            sym = "clash_%d" % k
            items.append((k + 1, 0x3000 + k + fileidx * 0x100000, sym))
        else:
            raise SystemExit("unknown mode: " + mode)
    data = build("file%d.cpp" % fileidx, items)
    with open(out, "w") as f:
        f.write("\t.text\n")
        # Give the first file the entry point so the link needs no --entry.
        if fileidx == 0:
            f.write("\t.global _start\n_start:\n\tnop\n")
        f.write('\t.file\t"file%d.cpp"\n' % fileidx)
        f.write('\t.section .llvm.odr,"0x2400000",@llvm_odrtab\n')
        for i in range(0, len(data), 8):
            chunk = data[i : i + 8]
            f.write("\t.byte " + ", ".join("0x%02x" % b for b in chunk) + "\n")


if __name__ == "__main__":
    main()
