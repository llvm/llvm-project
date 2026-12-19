! Under unified shared memory, atomics in device code may access host memory,
! which can be fine-grained or remote.

! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-is-device -cpp %s -o - | FileCheck -check-prefix=DEFAULT %s
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-is-device -cpp -DUSM %s -o - | FileCheck -check-prefix=USM %s
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-is-device -cpp -fopenmp-force-usm %s -o - | FileCheck -check-prefix=USM %s

program test
#ifdef USM
  !$omp requires unified_shared_memory
#endif
  implicit none
  real(8) :: x
  x = 0
  !DEFAULT-NOT: fine_grained_memory
  !DEFAULT-NOT: remote_memory
  !USM: } atomic_control <fine_grained_memory = true, remote_memory = true>
  !$omp target
  !$omp atomic
  x = x + 1
  !$omp end target
end program test
