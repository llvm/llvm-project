#!/usr/bin/env python3

import struct
import sys
import zlib

SYMBOL = b"transactional_symbol"


def be32(value):
    return struct.pack(">I", value)


def item(odr_hash, line=1, symbol=SYMBOL):
    return (be32(line) + be32(odr_hash) + be32(len(symbol)) + symbol +
            be32(len(symbol)) + symbol)


def table(odr_hash):
    filename = b"input.cc"
    return (
        be32(1)
        + be32(len(filename))
        + filename
        + be32(1)
        + item(odr_hash)
    )


def compressed(raw):
    return struct.pack("<IIQQ", 1, 0, len(raw), 1) + zlib.compress(raw)


def make_payload(mode):
    good = table(0x11111111)
    if mode in ("good", "conflict"):
        if mode == "conflict":
            good = table(0x22222222)
        return compressed(good)
    if mode == "corrupt-zlib":
        return struct.pack("<IIQQ", 1, 0, len(good), 1) + b"not-zlib"
    if mode == "huge-file-count":
        return compressed(be32(0xFFFFFFFF))
    if mode == "partial-record":
        filename = b"bad.cc"
        first = item(0x22222222)
        # The second item has all fixed fields, but its claimed string is
        # truncated. The first item must not escape the section transaction.
        second = be32(2) + be32(0x33333333) + be32(32) + b"x"
        raw = (
            be32(1)
            + be32(len(filename))
            + filename
            + be32(2)
            + first
            + second
        )
        return compressed(raw)
    if mode == "trailing-byte":
        return compressed(table(0x22222222) + b"\x00")
    raise SystemExit("unknown mode: " + mode)


def main():
    output, mode = sys.argv[1:]
    payload = make_payload(mode)
    with open(output, "w") as stream:
        stream.write("\t.text\n")
        if mode == "good":
            stream.write("\t.globl _start\n_start:\n\tnop\n")
        stream.write('\t.section .llvm.odr,"0x2400800",@llvm_odrtab\n')
        for offset in range(0, len(payload), 16):
            values = ", ".join(
                "0x%02x" % byte for byte in payload[offset : offset + 16]
            )
            stream.write("\t.byte " + values + "\n")


if __name__ == "__main__":
    main()
