! REQUIRES: amdgpu-registered-target
! RUN: %flang_fc1 -triple amdgcn-amd-amdhsa -O1 -emit-llvm %s -o - | FileCheck %s --implicit-check-not=__ocml

! A complex power with a negative constant exponent is still expanded inline
! for a target that does not lower the power to a runtime call.

! CHECK-LABEL: define void @powi_test_(
! CHECK: fdiv
! CHECK: ret void
subroutine powi_test(a, b)
  integer, parameter :: k = -2
  complex :: a, b
  b = a**k
end subroutine
