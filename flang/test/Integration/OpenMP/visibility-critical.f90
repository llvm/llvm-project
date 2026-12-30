! This directory can be used to add Integration tests involving multiple stages
! of the compiler (for eg. from Fortran to LLVM IR). It should not contain
! executable tests. We should only add tests here sparingly and only if there is
! no other way to test. Repeat this message in each test that is added to this
! directory and sub-directories.

! This test checks LLVM IR because -fvisibility= is applied after MLIR is
! translated to LLVM IR; no earlier stage shows the visibility.
! CRITICAL locks are shared by name across the whole program, so -fvisibility=
! must leave them alone. User symbols still follow the flag.

! RUN: %flang_fc1 -emit-llvm -fopenmp -fvisibility=hidden %s -o - | FileCheck %s -DVIS=hidden
! RUN: %flang_fc1 -emit-llvm -fopenmp -fvisibility=protected %s -o - | FileCheck %s -DVIS=protected

! CHECK-DAG: @_QMmEtp = [[VIS]] global i32 1
! CHECK-DAG: @_QMmEtp.cache = common [[VIS]] global
! CHECK-DAG: @.gomp_critical_user_mylock.var = common global
! CHECK-DAG: @.gomp_critical_user_.var = common global
! CHECK-DAG: define [[VIS]] void @s_(

module m
  integer :: tp = 1
  !$omp threadprivate(tp)
end module

subroutine s(x)
  use m
  integer :: x
  !$omp critical (mylock)
  x = x + tp
  !$omp end critical (mylock)
  !$omp critical
  x = x + 1
  !$omp end critical
end subroutine
