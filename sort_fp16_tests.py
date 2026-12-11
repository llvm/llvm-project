#!/usr/bin/env python3
"""
Reorder the AVX-512 FP16 llvm-mca assembly inputs by the requested mnemonic
families. Existing instruction lines and repeated test blocks are preserved.
The generated CHECK section is left untouched; regenerate it afterwards.
Run from the llvm-project repository root:
    python3 reorder_avx512fp16.py
"""

from pathlib import Path
import re
import sys

FILES = [
    Path("llvm/test/tools/llvm-mca/X86/Generic/resources-avx512fp16.s"),
    Path("llvm/test/tools/llvm-mca/X86/Generic/resources-avx512fp16vl.s"),
]

INSTRUCTION_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9]*)\s+")

# Category order requested:
# 1 binary arithmetic, 2 comparisons, 3 conversions, 4 FMA,
# 5 complex FMA, 6 max/min, 7 reciprocal/sqrt,
# 8 rounding/scale/reduce, 9 exponent/mantissa, 10 FP classify,
# 11 moves, 12 everything else alphabetically.
BINARY_ORDER = ("vadd", "vsub", "vmul", "vdiv")
FMA_ORDER = (
    "vfmadd",
    "vfmsub",
    "vfnmadd",
    "vfnmsub",
    "vfmaddsub",
    "vfmsubadd",
)
COMPLEX_FMA_PREFIXES = ("vfcmadd", "vfcmul", "vfmaddc", "vfmulc")
MAXMIN_ORDER = ("vmax", "vmin")
RECIP_SQRT_ORDER = ("vrcp", "vrsqrt", "vsqrt")
ROUND_SCALE_REDUCE_ORDER = ("vrndscale", "vreduce", "vscalef")
EXPONENT_ORDER = ("vgetexp", "vgetmant")


def starts_with_any(mnemonic, prefixes):
    return any(mnemonic.startswith(prefix) for prefix in prefixes)


def prefix_rank(mnemonic, prefixes):
    for index, prefix in enumerate(prefixes):
        if mnemonic.startswith(prefix):
            return index
    return len(prefixes)


def sort_key(block):
    mnemonic = block["mnemonic"]

    if starts_with_any(mnemonic, BINARY_ORDER):
        return (0, prefix_rank(mnemonic, BINARY_ORDER), mnemonic)
    if mnemonic.startswith(("vcmp", "vcomi", "vucomi")):
        return (1, 0, mnemonic)
    if mnemonic.startswith("vcvt"):
        return (2, 0, mnemonic)

    # Test the longer fused-operation prefixes before their shorter prefixes.
    if starts_with_any(mnemonic, ("vfmaddsub", "vfmsubadd")):
        return (3, FMA_ORDER.index(
            next(p for p in FMA_ORDER if mnemonic.startswith(p))
        ), mnemonic)
    if starts_with_any(mnemonic, FMA_ORDER[:4]):
        return (3, FMA_ORDER.index(
            next(p for p in FMA_ORDER[:4] if mnemonic.startswith(p))
        ), mnemonic)

    if starts_with_any(mnemonic, COMPLEX_FMA_PREFIXES):
        return (4, 0, mnemonic)
    if starts_with_any(mnemonic, MAXMIN_ORDER):
        return (5, prefix_rank(mnemonic, MAXMIN_ORDER), mnemonic)
    if starts_with_any(mnemonic, RECIP_SQRT_ORDER):
        return (6, prefix_rank(mnemonic, RECIP_SQRT_ORDER), mnemonic)
    if starts_with_any(mnemonic, ROUND_SCALE_REDUCE_ORDER):
        return (7, prefix_rank(mnemonic, ROUND_SCALE_REDUCE_ORDER), mnemonic)
    if starts_with_any(mnemonic, EXPONENT_ORDER):
        return (8, prefix_rank(mnemonic, EXPONENT_ORDER), mnemonic)
    if mnemonic.startswith("vfpclass"):
        return (9, 0, mnemonic)
    if mnemonic.startswith("vmov"):
        return (10, 0, mnemonic)
    return (11, 0, mnemonic)


def split_source(source_lines):
    """Split the assembly input into mnemonic blocks, retaining comments."""
    preamble = []
    blocks = []
    pending = []
    current = []
    current_mnemonic = None
    seen_instruction = False

    for line in source_lines:
        # The generated FileCheck output begins here. It is not assembly input.
        if line.startswith("# CHECK:") or line.startswith("# CHECK-LABEL:"):
            break

        match = INSTRUCTION_RE.match(line)
        if match:
            mnemonic = match.group(1).lower()
            seen_instruction = True
            if current and mnemonic != current_mnemonic:
                blocks.append({
                    "mnemonic": current_mnemonic,
                    "text": "".join(current),
                })
                current = []
                current_mnemonic = None

            if not current:
                current = pending
                pending = []
                current_mnemonic = mnemonic
            else:
                current.extend(pending)
                pending = []
            current.append(line)
        else:
            if seen_instruction:
                pending.append(line)
            else:
                preamble.append(line)

    if current:
        current.extend(pending)
        blocks.append({"mnemonic": current_mnemonic, "text": "".join(current)})
    elif pending:
        # Preserve any trailing source comments/blank lines.
        if blocks:
            blocks[-1]["text"] += "".join(pending)
        else:
            preamble.extend(pending)

    # Keep any generated CHECK section exactly as it was.
    check_index = next(
        (i for i, line in enumerate(source_lines)
         if line.startswith("# CHECK:") or line.startswith("# CHECK-LABEL:")),
        len(source_lines),
    )
    check_tail = source_lines[check_index:]
    return preamble, blocks, check_tail


def main():
    for path in FILES:
        if not path.is_file():
            print(f"error: cannot find {path}; run this script from the repo root",
                  file=sys.stderr)
            return 1

        original = path.read_text()
        lines = original.splitlines(keepends=True)
        preamble, blocks, check_tail = split_source(lines)

        if not blocks:
            print(f"error: no assembly instruction blocks found in {path}",
                  file=sys.stderr)
            return 1

        ordered = sorted(blocks, key=sort_key)
        updated = "".join(preamble)
        updated += "\n\n".join(
            block["text"].rstrip("\n") for block in ordered
        ) + "\n\n"
        updated += "".join(check_tail)

        path.write_text(updated)
        print(f"Reordered {path}: {len(blocks)} mnemonic blocks; "
              "instruction blocks and duplicates preserved.")

    print("\nNow regenerate the llvm-mca FileCheck assertions for both files.")
    print("Do not submit until the tests pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

