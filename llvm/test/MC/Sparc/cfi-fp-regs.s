! RUN: llvm-mc -triple=sparcv9 %s | FileCheck %s
! RUN: llvm-mc -triple=sparcv9 %s | llvm-mc -triple=sparcv9 -filetype=obj \
! RUN:   | llvm-readelf -x .eh_frame - | FileCheck %s --check-prefix=HEX

! %f0-%f31 are 32-63. The even registers %f32-%f62 are 64-94.

! HEX: 00072007 3f074007
! HEX: 42074807 5e000000

f:
  .cfi_startproc
! CHECK:      .cfi_undefined %f0
  .cfi_undefined 32
! CHECK-NEXT: .cfi_undefined %f31
  .cfi_undefined 63
! CHECK-NEXT: .cfi_undefined %f32
  .cfi_undefined 64
! CHECK-NEXT: .cfi_undefined %f34
  .cfi_undefined 66
! CHECK-NEXT: .cfi_undefined %f40
  .cfi_undefined 72
! CHECK-NEXT: .cfi_undefined %f62
  .cfi_undefined 94
  nop
  .cfi_endproc
