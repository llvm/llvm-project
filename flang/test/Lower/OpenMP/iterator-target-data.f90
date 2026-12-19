! RUN: split-file %s %t
! RUN: %flang_fc1 -emit-llvm -O1 -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -o - %t/enter-folded.f90 \
! RUN:   2>&1 | FileCheck %s --check-prefix=ENTER
! RUN: %flang_fc1 -emit-llvm -O1 -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -o - %t/enter-live.f90 \
! RUN:   2>&1 | FileCheck %s --check-prefix=ENTER
! RUN: %flang_fc1 -emit-llvm -O1 -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -o - %t/exit-folded.f90 \
! RUN:   2>&1 | FileCheck %s --check-prefix=EXIT
! RUN: %flang_fc1 -emit-llvm -O1 -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -o - %t/exit-live.f90 \
! RUN:   2>&1 | FileCheck %s --check-prefix=EXIT
! RUN: %flang_fc1 -emit-llvm -O1 -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -o - %t/update-folded.f90 \
! RUN:   2>&1 | FileCheck %s --check-prefix=UPDATE
! RUN: %flang_fc1 -emit-llvm -O1 -fopenmp -fopenmp-version=52 \
! RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -o - %t/update-live.f90 \
! RUN:   2>&1 | FileCheck %s --check-prefix=UPDATE

! Iterated dependences on the standalone target data constructs: without
! 'nowait', each is an included task that waits for its dependences first.
! ENTER: call void @__kmpc_omp_wait_deps(ptr {{.*}}, i32 {{.*}}, i32 1,
! ENTER: call void @__tgt_target_data_begin_mapper(
! EXIT: call void @__kmpc_omp_wait_deps(ptr {{.*}}, i32 {{.*}}, i32 1,
! EXIT: call void @__tgt_target_data_end_mapper(
! UPDATE: call void @__kmpc_omp_wait_deps(ptr {{.*}}, i32 {{.*}}, i32 1,
! UPDATE: call void @__tgt_target_data_update_mapper(

!--- enter-folded.f90
subroutine s(a)
  integer :: a(2)
  !$omp target enter data map(to:a) &
  !$omp& depend(iterator(i=1:1), in:a(1+0*i))
end

!--- enter-live.f90
subroutine s(a)
  integer :: a(2)
  !$omp target enter data map(to:a) &
  !$omp& depend(iterator(i=1:1), in:a(i))
end

!--- exit-folded.f90
subroutine s(a)
  integer :: a(2)
  !$omp target exit data map(from:a) &
  !$omp& depend(iterator(i=1:1), in:a(1+0*i))
end

!--- exit-live.f90
subroutine s(a)
  integer :: a(2)
  !$omp target exit data map(from:a) &
  !$omp& depend(iterator(i=1:1), in:a(i))
end

!--- update-folded.f90
subroutine s(a)
  integer :: a(2)
  !$omp target update to(a) &
  !$omp& depend(iterator(i=1:1), in:a(1+0*i))
end

!--- update-live.f90
subroutine s(a)
  integer :: a(2)
  !$omp target update to(a) &
  !$omp& depend(iterator(i=1:1), in:a(i))
end
