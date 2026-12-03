! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 %s -o - | FileCheck %s
! RUN: bbc -emit-hlfir -fopenmp -fopenmp-version=60 %s -o - | FileCheck %s

! OpenMP 6.0 treats DELETE as a modifier. If no map type is specified,
! it defaults to STORAGE, overriding the construct's usual default.
! CHECK-LABEL: func.func @_QPdelete_default(
! CHECK: omp.map.info {{.*}}map_clauses(delete, storage){{.*}}name("a")
! CHECK: omp.target_exit_data
subroutine delete_default(a)
  integer :: a
  !$omp target exit data map(delete: a)
end subroutine

! An explicit assigning map type must still be honored.
! CHECK-LABEL: func.func @_QPdelete_from(
! CHECK: omp.map.info {{.*}}map_clauses(from, delete){{.*}}name("a")
! CHECK: omp.target_exit_data
subroutine delete_from(a)
  integer :: a
  !$omp target exit data map(delete, from: a)
end subroutine

! CHECK-LABEL: func.func @_QPdelete_storage(
! CHECK: omp.map.info {{.*}}map_clauses(delete, storage){{.*}}name("a")
! CHECK: omp.target_exit_data
subroutine delete_storage(a)
  integer :: a
  !$omp target exit data map(delete, storage: a)
end subroutine
