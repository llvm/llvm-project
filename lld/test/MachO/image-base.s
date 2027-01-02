# REQUIRES: x86
## -image_base places the first segment after __PAGEZERO, -segaddr fixes the
## start address of a named segment, and -seg_page_size rounds a segment's
## size up to a multiple of its page size (the global -segalign minimum
## stays the floor).

# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %s -o %t.o
# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 -static \
# RUN:     -image_base 0x200000000 -segaddr __DATA 0x200010000 \
# RUN:     -seg_page_size __DATA 0x4000 -o %t/static %t.o
# RUN: llvm-readobj --macho-segment %t/static | FileCheck %s

# CHECK:      Name: __TEXT
# CHECK-NEXT: Size:
# CHECK-NEXT: vmaddr: 0x200000000
# CHECK-NEXT: vmsize:
# CHECK:      Name: __DATA
# CHECK-NEXT: Size:
# CHECK-NEXT: vmaddr: 0x200010000
# CHECK-NEXT: vmsize: 0x4000

## ld64 only honors -image_base for -static output; it warns and zeroes the
## address otherwise.
# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 \
# RUN:     -image_base 0x200000000 -o %t/dyn %t.o 2>&1 \
# RUN:     | FileCheck %s --check-prefix=WARN
# WARN: warning: -image_base is only implemented for -static output, ignoring

## A fixed segment below the floating cursor is placed at its address and does
## not drag the cursor down with it (ld64's fixed/floating placement).
# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 -static \
# RUN:     -image_base 0x200010000 -segaddr __DATA 0x200000000 -o %t/fixed %t.o
# RUN: llvm-readobj --macho-segment %t/fixed | FileCheck %s --check-prefix=FIXED

# FIXED:      Name: __TEXT
# FIXED-NEXT: Size:
# FIXED-NEXT: vmaddr: 0x200010000
# FIXED:      Name: __DATA
# FIXED-NEXT: Size:
# FIXED-NEXT: vmaddr: 0x200000000

## Overlapping fixed segments are diagnosed.
# RUN: not %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 \
# RUN:     -static -image_base 0x200000000 -segaddr __DATA 0x200000000 \
# RUN:     -o %t/overlap %t.o 2>&1 | FileCheck %s --check-prefix=OVERLAP
# OVERLAP: error: segments {{.*}} overlap

.globl _main
_main:
  ret

.data
.quad 0
