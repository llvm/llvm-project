# RUN: llvm-mc -triple xtensa -filetype=obj %s | llvm-readelf -x .eh_frame --unwind - | FileCheck %s

#CHECK:      DW_CFA_def_cfa_offset: +16
#CHECK-NEXT: DW_CFA_def_cfa_register: reg0
#CHECK-NEXT: DW_CFA_def_cfa_register: reg1
#CHECK-NEXT: DW_CFA_def_cfa_register: reg19

  .cfi_startproc
  .cfi_def_cfa_offset 16
  .cfi_def_cfa_register a0
  .cfi_def_cfa_register sp
  .cfi_def_cfa_register f0
  .cfi_endproc
