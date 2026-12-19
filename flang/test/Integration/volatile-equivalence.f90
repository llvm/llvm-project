! RUN: %flang_fc1 -emit-llvm -O0 %s -o - | FileCheck %s
! RUN: %flang_fc1 -emit-llvm -O2 %s -o - | FileCheck %s

! Test that stores to a VOLATILE variable that is a member of an EQUIVALENCE
! group are volatile, and are not removed by the optimizer.

! CHECK-LABEL: define {{.*}}void @with_equivalence_(
! CHECK: store volatile float 1.000000e+00, ptr {{.*}}
! CHECK: store volatile float 2.000000e+00, ptr {{.*}}
subroutine with_equivalence()
  real, volatile :: a, b
  equivalence (a, b)
  b = 1.0
  b = 2.0
end subroutine

! CHECK-LABEL: define {{.*}}void @without_equivalence_(
! CHECK: store volatile float 1.000000e+00, ptr {{.*}}
! CHECK: store volatile float 2.000000e+00, ptr {{.*}}
subroutine without_equivalence()
  real, volatile :: b
  b = 1.0
  b = 2.0
end subroutine

! CHECK-LABEL: define {{.*}}void @with_common_equivalence_(
! CHECK: store volatile float 3.000000e+00, ptr {{.*}}
! CHECK: store volatile float 4.000000e+00, ptr {{.*}}
subroutine with_common_equivalence()
  real, volatile :: a, b
  common /c/ a
  equivalence (a, b)
  b = 3.0
  b = 4.0
end subroutine
