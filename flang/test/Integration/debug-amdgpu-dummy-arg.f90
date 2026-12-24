! A dummy argument is passed by reference, so its debug info describes it as
! the memory at the argument's address. On AMDGPU, that 64-bit address arrives
! in two 32-bit VGPRs, which must not be described as two pieces of the
! argument itself, or a debugger can't read it. Here the call makes the
! function spill the addresses, so each argument is read through the address
! in its stack slot, and no location is made of pieces.
! REQUIRES: amdgpu-registered-target

! RUN: %flang_fc1 -triple amdgcn-amd-amdhsa -target-cpu gfx1100 -emit-obj -debug-info-kind=standalone -O0 %s -o %t.o
! RUN: llvm-dwarfdump --debug-info %t.o | FileCheck %s --implicit-check-not=DW_OP_piece

! CHECK-LABEL: DW_AT_name ("test_by_ref")
! CHECK:       DW_TAG_formal_parameter
! CHECK-NEXT:    DW_AT_location (0x{{[0-9a-f]+}}:
! CHECK-NEXT:      [0x{{[0-9a-f]+}}, 0x{{[0-9a-f]+}}): DW_OP_bregx SGPR{{[0-9]+}}+{{[0-9]+}}, DW_OP_deref)
! CHECK-NEXT:    DW_AT_name ("x")
! CHECK:       DW_TAG_formal_parameter
! CHECK-NEXT:    DW_AT_location (0x{{[0-9a-f]+}}:
! CHECK-NEXT:      [0x{{[0-9a-f]+}}, 0x{{[0-9a-f]+}}): DW_OP_bregx SGPR{{[0-9]+}}+{{[0-9]+}}, DW_OP_deref)
! CHECK-NEXT:    DW_AT_name ("y")
subroutine test_by_ref(x, y)
  integer :: x, y
  y = x + 1
  call foo(y)
end subroutine
