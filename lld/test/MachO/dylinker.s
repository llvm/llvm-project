# REQUIRES: x86
## -dylinker produces an MH_DYLINKER image (a dynamic linker, as used when
## building dyld itself): it carries LC_ID_DYLINKER instead of LC_ID_DYLIB,
## and its entry point (__dyld_start by default) rides an LC_UNIXTHREAD --
## the kernel only honors LC_MAIN at load depth 1.

# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %s -o %t.o
# RUN: %no-arg-lld -arch x86_64 -platform_version macos 13.0 13.0 -dylinker \
# RUN:     %t.o -o %t/dyld
# RUN: llvm-objdump --macho --all-headers %t/dyld | FileCheck %s

# CHECK:       cmd LC_ID_DYLINKER
# CHECK:       cmd LC_SYMTAB
# CHECK:       cmd LC_UNIXTHREAD
# CHECK-NOT:   cmd LC_MAIN
# CHECK-NOT:   cmd LC_LOAD_DYLINKER

## -install_name overrides the install name (the stock dyld is
## /usr/lib/dyld).
# RUN: %no-arg-lld -arch x86_64 -platform_version macos 13.0 13.0 -dylinker \
# RUN:     -install_name /usr/lib/dyld %t.o -o %t/dyld2
# RUN: llvm-objdump --macho --all-headers %t/dyld2 | FileCheck %s --check-prefix=NAME

# NAME: cmd LC_ID_DYLINKER
# NAME: name /usr/lib/dyld

.globl __dyld_start
__dyld_start:
  ret
