! This directory can be used to add Integration tests involving multiple stages
! of the compiler (for eg. from Fortran to LLVM IR). It should not contain
! executable tests. We should only add tests here sparingly and only if there is
! no other way to test. Repeat this message in each test that is added to this
! directory and sub-directories.

! This test checks LLVM IR because -fvisibility= is applied after MLIR is
! translated to LLVM IR; no earlier stage shows the visibility.
! -fvisibility= must not hide the device symbols that the host looks up by name.

! REQUIRES: nvptx-registered-target
! RUN: %flang_fc1 -triple nvptx64-nvidia-cuda -emit-llvm -fopenmp -fopenmp-version=50 \
! RUN:   -fopenmp-is-target-device -fvisibility=hidden %s -o - | FileCheck %s

! CHECK-DAG: @_QMmEto_var = {{(protected )?}}global i32 7
! CHECK-DAG: @__omp_offloading_{{.*}}_exec_mode = weak protected constant
! CHECK-DAG: @__omp_offloading_{{.*}}_kernel_environment = weak_odr protected constant
! CHECK-DAG: @llvm.compiler.used = appending global
! CHECK-DAG: define weak_odr protected ptx_kernel void @__omp_offloading_{{.*}}(

module m
  integer :: to_var = 7
  !$omp declare target to(to_var)
end module

subroutine s(a)
  use m
  integer :: a
  !$omp target map(tofrom: a)
  a = a + to_var
  !$omp end target
end subroutine
