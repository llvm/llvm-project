# RUN: not llvm-mc -triple=nanomips-elf -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck %s

# MIPS relocation names are not accepted on nanoMIPS.
  .reloc ., R_MIPS_JALR, foo       # CHECK: :[[@LINE]]:13: error: unknown relocation name
  .reloc ., R_MICROMIPS_JALR, foo  # CHECK: :[[@LINE]]:13: error: unknown relocation name
  .reloc ., R_MIPS_32, 8           # CHECK: :[[@LINE]]:13: error: unknown relocation name
  .reloc ., R_MIPS_NONE, 8         # CHECK: :[[@LINE]]:13: error: unknown relocation name
  .reloc ., BFD_RELOC_8, foo       # CHECK: :[[@LINE]]:13: error: unknown relocation name
  nop32

# 8-byte data relocations are not supported.
  .data
  .8byte foo                       # CHECK: :[[@LINE]]:10: error: nanoMIPS does not support 8 byte relocations
