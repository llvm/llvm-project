# REQUIRES: aarch64
## -kernel generates a static MH_EXECUTE image that is not loaded by dyld
## (e.g. the XNU kernel): no dyld load commands -- no LC_DYLD_INFO, no
## LC_LOAD_DYLINKER, no LC_MAIN, and no ad-hoc code signature by default --
## with the entry point described by LC_UNIXTHREAD instead.

# RUN: llvm-mc -filetype=obj -triple=arm64e-apple-macos %s -o %t.o
# RUN: %no-arg-lld -arch arm64e -platform_version macos 13.0 13.0 \
# RUN:     -static -kernel -e _main %t.o -o %t/kernel
# RUN: llvm-objdump --macho --all-headers %t/kernel | FileCheck %s

# CHECK:       cmd LC_SYMTAB
# CHECK-NOT:   cmd LC_DYLD_INFO
# CHECK-NOT:   cmd LC_LOAD_DYLINKER
# CHECK-NOT:   cmd LC_MAIN
# CHECK-NOT:   cmd LC_CODE_SIGNATURE
# CHECK:       cmd LC_UNIXTHREAD

# RUN: not %no-arg-lld -arch arm64e -platform_version macos 13.0 13.0 \
# RUN:     -kernel %t.o -o %t/k 2>&1 | FileCheck --check-prefix=ERR-STATIC %s
# ERR-STATIC: error: -kernel must be used with -static

# RUN: not %no-arg-lld -arch arm64e -platform_version macos 13.0 13.0 \
# RUN:     -static -kernel -fixup_chains %t.o -o %t/k 2>&1 \
# RUN:     | FileCheck --check-prefix=ERR-CHAINS %s
# ERR-CHAINS: error: -fixup_chains is not yet supported with -kernel

.globl _main
.p2align 2
_main:
  ret
