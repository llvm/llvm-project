! RUN: %flang_fc1 -emit-llvm -o - %s | FileCheck %s
! End-to-end check that !DIR$ ALIGN reaches LLVM IR for globals, locals and
! automatic arrays.

module align_mod
  !dir$ align(128) :: modvar
  real :: modvar(100)
end module
! CHECK: @_QMalign_modEmodvar = global [100 x float] zeroinitializer, align 128

subroutine test(n)
  integer :: n
  !dir$ align(64) :: a, b
  real :: a(10)
  real :: b(n)
  !dir$ align(32) :: s
  real(8) :: s
  call use_real(a)
  call use_real(b)
  call use_real8(s)
end subroutine
! CHECK-LABEL: define void @test_(
! CHECK-DAG: alloca [10 x float], i64 1, align 64
! CHECK-DAG: alloca double, i64 1, align 32
! CHECK-DAG: alloca float, i64 %{{.*}}, align 64
