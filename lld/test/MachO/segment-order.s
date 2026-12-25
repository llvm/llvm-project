# REQUIRES: x86
## -segment_order lists segments in their desired layout order for -static
## output, mirroring ld64: listed segments are laid out in the given order,
## an unlisted __PAGEZERO stays first, and unlisted __TEXT / __DATA follow
## the listed ones. __LINKEDIT is always laid out last.

# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %s -o %t.o
# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 -static \
# RUN:     -segment_order __DATA:__TEXT -o %t/order %t.o
# RUN: llvm-readobj --macho-segment %t/order | FileCheck %s

# CHECK:      Name: __DATA
# CHECK:      Name: __TEXT
# CHECK:      Name: __LINKEDIT

# RUN: not %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 \
# RUN:     -static -segment_order __DATA:__TEXT -segment_order __TEXT:__DATA \
# RUN:     -o %t/twice %t.o 2>&1 | FileCheck %s --check-prefix=ERR
# ERR: error: -segment_order used more than once

.globl _main
_main:
  ret

.data
.quad 0
