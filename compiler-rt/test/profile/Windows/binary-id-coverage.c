// REQUIRES: target={{.*windows-msvc.*}}
// REQUIRES: lld-available

// RUN: rm -rf %t.dir && split-file %s %t.dir
// RUN: mkdir %t.dir/empty
// RUN: %clang_profgen -fcoverage-mapping -fuse-ld=lld -Wl,-build-id -DVARIANT=1 %t.dir/main.c -o %t.dir/match.exe
// RUN: %clang_profgen -fcoverage-mapping -fuse-ld=lld -Wl,-build-id -DVARIANT=2 %t.dir/main.c -o %t.dir/mismatch.exe
// RUN: env LLVM_PROFILE_FILE=%t.dir/single.profraw %run %t.dir/match.exe
// RUN: llvm-profdata merge -o %t.dir/single.profdata %t.dir/single.profraw
// RUN: %python %t.dir/check-ids.py %t.dir/single.profraw %t.dir/match.exe
// RUN: %python %t.dir/check-ids.py %t.dir/single.profdata %t.dir/match.exe
// RUN: %python %t.dir/check-ids.py --different %t.dir/single.profdata %t.dir/mismatch.exe
// RUN: llvm-cov export --format=lcov --check-binary-ids --debuginfod=false --debug-file-directory=%t.dir/empty --instr-profile=%t.dir/single.profdata %t.dir/match.exe > %t.dir/single.lcov
// RUN: FileCheck %s --check-prefix=MATCH < %t.dir/single.lcov
// RUN: not llvm-cov export --format=lcov --check-binary-ids --debuginfod=false --debug-file-directory=%t.dir/empty --instr-profile=%t.dir/single.profdata %t.dir/mismatch.exe 2>&1 | FileCheck %s --check-prefix=MISSING

// RUN: %clang_profgen -fcoverage-mapping -fuse-ld=lld -Wl,-build-id -Wl,-dll %t.dir/foo.c -o %t.dir/foo.dll
// RUN: %clang_profgen -fcoverage-mapping -fuse-ld=lld -Wl,-build-id -DUSE_DLL %t.dir/main.c %t.dir/foo.lib -o %t.dir/main.exe
// RUN: env LLVM_PROFILE_FILE=%t.dir/multiple.profraw %run %t.dir/main.exe
// RUN: llvm-profdata merge -o %t.dir/multiple.profdata %t.dir/multiple.profraw
// RUN: %python %t.dir/check-ids.py %t.dir/multiple.profraw %t.dir/main.exe %t.dir/foo.dll
// RUN: %python %t.dir/check-ids.py %t.dir/multiple.profdata %t.dir/main.exe %t.dir/foo.dll
// RUN: llvm-cov export --format=lcov --check-binary-ids --debuginfod=false --debug-file-directory=%t.dir/empty --instr-profile=%t.dir/multiple.profdata %t.dir/main.exe -object %t.dir/foo.dll > %t.dir/multiple.lcov
// RUN: FileCheck %s --check-prefix=DLL < %t.dir/multiple.lcov
// RUN: not llvm-cov export --format=lcov --check-binary-ids --debuginfod=false --debug-file-directory=%t.dir/empty --instr-profile=%t.dir/multiple.profdata %t.dir/main.exe 2>&1 | FileCheck %s --check-prefix=MISSING

// MATCH: FNDA:1,main
// DLL: FNDA:1,foo
// MISSING: Missing binary ID:

//--- main.c
#ifdef USE_DLL
__declspec(dllimport) int foo(void);
int main(void) { return foo() != 7; }
#else
int main(void) {
  volatile int value = VARIANT;
  return value != VARIANT;
}
#endif

//--- foo.c
__declspec(dllexport) int foo(void) { return 7; }

//--- check-ids.py
import re
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
different = args[0] == "--different"
if different:
    args = args[1:]
profile, *images = args
output = subprocess.check_output(
    ["llvm-profdata", "show", "--binary-ids", profile], text=True
)
ids = re.findall(r"(?m)^([0-9a-f]{32})\s*$", output)
assert len(ids) == len(images), (ids, images)
signatures = []
for image in images:
    output = subprocess.check_output(
        ["llvm-readobj", "--coff-debug-directory", image], text=True
    )
    entries = re.findall(r"(?ms)^  DebugEntry \{\n(.*?)(?=^  \})", output)
    codeview_entries = [
        entry
        for entry in entries
        if re.search(r"(?m)^\s*Type: CodeView \(", entry)
    ]
    assert len(codeview_entries) == 1, (image, codeview_entries)
    offsets = re.findall(
        r"(?m)^\s*PointerToRawData: 0x([0-9A-Fa-f]+)", codeview_entries[0]
    )
    assert len(offsets) == 1, (image, offsets)
    offset = int(offsets[0], 16)
    data = Path(image).read_bytes()
    assert data[offset : offset + 4] == b"RSDS", image
    signature = data[offset + 4 : offset + 20]
    assert len(signature) == 16, image
    signatures.append(signature.hex())
if different:
    assert ids != signatures, (ids, signatures)
else:
    assert sorted(ids) == sorted(signatures), (ids, signatures)
