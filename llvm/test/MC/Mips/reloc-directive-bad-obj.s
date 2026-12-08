# RUN: not llvm-mc -triple mips-unknown-linux %s \
# RUN:     -target-abi=o32 -filetype=obj -o /dev/null 2>&1 | FileCheck %s
.text
nop
.reloc foo, R_MIPS_32, .text  # CHECK: :[[@LINE]]:8: error: .reloc offset is not relative to a section
nop
nop
.reloc bar, R_MIPS_32, .text  # CHECK: :[[@LINE]]:8: error: .reloc offset is not relative to a section
nop
.reloc ., R_MIPS_SHIFT5, .text+4  # CHECK: error: unsupported non-zero addend for .reloc
nop
.section .space_err,"ax"
.space 8
.reloc 4, R_MIPS_32, .text+8  # CHECK: error: cannot encode addend for .reloc outside fragment data
