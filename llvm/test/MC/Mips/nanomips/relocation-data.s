# RUN: llvm-mc -triple=nanomips-elf -filetype=obj %s -o - \
# RUN:   | llvm-readobj -r - | FileCheck %s

# nanoMIPS data relocations and .reloc directives. nanoMIPS uses RELA, so the
# addends are in the relocations.

# CHECK:      Relocations [
# CHECK-NEXT:   Section ({{[0-9]+}}) .rela.text {
# CHECK-NEXT:     0x0 R_NANOMIPS_NONE foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_32 foo 0x4
# CHECK-NEXT:     0x2 R_NANOMIPS_64 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_NEG foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_ASHIFTR_1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_UNSIGNED_8 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_SIGNED_8 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_UNSIGNED_16 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_SIGNED_16 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_RELATIVE foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GLOBAL foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_JUMP_SLOT foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_IRELATIVE foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC25_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC21_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC14_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC11_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC10_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC7_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC4_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL19_S2 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL18_S3 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL18 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL17_S1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL16_S2 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL7_S2 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL_HI20 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC_HI20 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_HI20 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_LO12 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GOT_DISP foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GOTPC_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GOTPC_HI20 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GOT_LO12 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GOT_CALL foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GOT_PAGE foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GOT_OFST foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_LO4_S2 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_RESERVED1 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_GPREL_LO12 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_SCN_DISP foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_COPY foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_ALIGN foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_FILL foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_MAX foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_INSN32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_FIXED foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_NORELAX foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_RELAX foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_SAVERESTORE foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_INSN16 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_JALR32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_JALR16 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_JUMPTABLE_LOAD foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_FRAME_REG foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_NOTRAMP foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_DTPMOD foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_DTPREL foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_TPREL foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_GD foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_GD_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_LD foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_LD_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_DTPREL12 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_DTPREL16 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_DTPREL_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_GOTTPREL foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_GOTTPREL_PC_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_TPREL12 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_TPREL16 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_TLS_TPREL_I32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_PC32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_NONE foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_UNSIGNED_16 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_32 foo 0x0
# CHECK-NEXT:     0x0 R_NANOMIPS_64 foo 0x0
# CHECK-NEXT:   }
# CHECK-NEXT:   Section ({{[0-9]+}}) .rela.data {
# CHECK-NEXT:     0x0 R_NANOMIPS_32 foo 0x0
# CHECK-NEXT:     0x4 R_NANOMIPS_32 foo 0x8
# CHECK-NEXT:     0x8 R_NANOMIPS_UNSIGNED_16 foo 0xFFFFFFFC
# CHECK-NEXT:     0xA R_NANOMIPS_UNSIGNED_8 foo 0x0
# CHECK-NEXT:   }
# CHECK-NEXT: ]

  .text
# Every relocation name, in NanoMips.def order.
  .reloc ., R_NANOMIPS_NONE, foo
  .reloc ., R_NANOMIPS_32, foo+4
  .reloc .+2, R_NANOMIPS_64, foo
  .reloc ., R_NANOMIPS_NEG, foo
  .reloc ., R_NANOMIPS_ASHIFTR_1, foo
  .reloc ., R_NANOMIPS_UNSIGNED_8, foo
  .reloc ., R_NANOMIPS_SIGNED_8, foo
  .reloc ., R_NANOMIPS_UNSIGNED_16, foo
  .reloc ., R_NANOMIPS_SIGNED_16, foo
  .reloc ., R_NANOMIPS_RELATIVE, foo
  .reloc ., R_NANOMIPS_GLOBAL, foo
  .reloc ., R_NANOMIPS_JUMP_SLOT, foo
  .reloc ., R_NANOMIPS_IRELATIVE, foo
  .reloc ., R_NANOMIPS_PC25_S1, foo
  .reloc ., R_NANOMIPS_PC21_S1, foo
  .reloc ., R_NANOMIPS_PC14_S1, foo
  .reloc ., R_NANOMIPS_PC11_S1, foo
  .reloc ., R_NANOMIPS_PC10_S1, foo
  .reloc ., R_NANOMIPS_PC7_S1, foo
  .reloc ., R_NANOMIPS_PC4_S1, foo
  .reloc ., R_NANOMIPS_GPREL19_S2, foo
  .reloc ., R_NANOMIPS_GPREL18_S3, foo
  .reloc ., R_NANOMIPS_GPREL18, foo
  .reloc ., R_NANOMIPS_GPREL17_S1, foo
  .reloc ., R_NANOMIPS_GPREL16_S2, foo
  .reloc ., R_NANOMIPS_GPREL7_S2, foo
  .reloc ., R_NANOMIPS_GPREL_HI20, foo
  .reloc ., R_NANOMIPS_PC_HI20, foo
  .reloc ., R_NANOMIPS_HI20, foo
  .reloc ., R_NANOMIPS_LO12, foo
  .reloc ., R_NANOMIPS_GPREL_I32, foo
  .reloc ., R_NANOMIPS_PC_I32, foo
  .reloc ., R_NANOMIPS_I32, foo
  .reloc ., R_NANOMIPS_GOT_DISP, foo
  .reloc ., R_NANOMIPS_GOTPC_I32, foo
  .reloc ., R_NANOMIPS_GOTPC_HI20, foo
  .reloc ., R_NANOMIPS_GOT_LO12, foo
  .reloc ., R_NANOMIPS_GOT_CALL, foo
  .reloc ., R_NANOMIPS_GOT_PAGE, foo
  .reloc ., R_NANOMIPS_GOT_OFST, foo
  .reloc ., R_NANOMIPS_LO4_S2, foo
  .reloc ., R_NANOMIPS_RESERVED1, foo
  .reloc ., R_NANOMIPS_GPREL_LO12, foo
  .reloc ., R_NANOMIPS_SCN_DISP, foo
  .reloc ., R_NANOMIPS_COPY, foo
  .reloc ., R_NANOMIPS_ALIGN, foo
  .reloc ., R_NANOMIPS_FILL, foo
  .reloc ., R_NANOMIPS_MAX, foo
  .reloc ., R_NANOMIPS_INSN32, foo
  .reloc ., R_NANOMIPS_FIXED, foo
  .reloc ., R_NANOMIPS_NORELAX, foo
  .reloc ., R_NANOMIPS_RELAX, foo
  .reloc ., R_NANOMIPS_SAVERESTORE, foo
  .reloc ., R_NANOMIPS_INSN16, foo
  .reloc ., R_NANOMIPS_JALR32, foo
  .reloc ., R_NANOMIPS_JALR16, foo
  .reloc ., R_NANOMIPS_JUMPTABLE_LOAD, foo
  .reloc ., R_NANOMIPS_FRAME_REG, foo
  .reloc ., R_NANOMIPS_NOTRAMP, foo
  .reloc ., R_NANOMIPS_TLS_DTPMOD, foo
  .reloc ., R_NANOMIPS_TLS_DTPREL, foo
  .reloc ., R_NANOMIPS_TLS_TPREL, foo
  .reloc ., R_NANOMIPS_TLS_GD, foo
  .reloc ., R_NANOMIPS_TLS_GD_I32, foo
  .reloc ., R_NANOMIPS_TLS_LD, foo
  .reloc ., R_NANOMIPS_TLS_LD_I32, foo
  .reloc ., R_NANOMIPS_TLS_DTPREL12, foo
  .reloc ., R_NANOMIPS_TLS_DTPREL16, foo
  .reloc ., R_NANOMIPS_TLS_DTPREL_I32, foo
  .reloc ., R_NANOMIPS_TLS_GOTTPREL, foo
  .reloc ., R_NANOMIPS_TLS_GOTTPREL_PC_I32, foo
  .reloc ., R_NANOMIPS_TLS_TPREL12, foo
  .reloc ., R_NANOMIPS_TLS_TPREL16, foo
  .reloc ., R_NANOMIPS_TLS_TPREL_I32, foo
  .reloc ., R_NANOMIPS_PC32, foo

# BFD_RELOC_* aliases.
  .reloc ., BFD_RELOC_NONE, foo
  .reloc ., BFD_RELOC_16, foo
  .reloc ., BFD_RELOC_32, foo
  .reloc ., BFD_RELOC_64, foo

  .data
  .4byte foo
  .4byte foo+8
  .2byte foo-4
  .byte foo
