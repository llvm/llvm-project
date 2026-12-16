! The ALLOCATE statement associated with an executable ALLOCATE directive is
! lowered as without the directive, which is ignored with a warning (without
! one under -fopenmp-simd): no omp.allocate_dir or omp.allocate_free is
! generated for its list items.

! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=51 %s -o - 2>&1 | FileCheck %s --implicit-check-not=omp.allocate --implicit-check-not=declarative
! RUN: %flang_fc1 -emit-hlfir -fopenmp-simd %s -o - 2>&1 | FileCheck %s --check-prefix=SIMD --implicit-check-not=omp.allocate --implicit-check-not=TODO

! CHECK-COUNT-5: warning: {{.*}}TODO : ALLOCATOR and ALIGN of the executable OpenMP ALLOCATE directive are not yet supported, the ALLOCATE statement uses the default allocation
! CHECK-NOT: warning:

subroutine one_directive
  real, allocatable :: a(:)
  print *, 'allocating'
  !$omp allocate(a)
  allocate(a(10))
end subroutine

! CHECK-LABEL: func.func @_QPone_directive()
! CHECK: %[[A:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFone_directiveEa")
! CHECK: %[[A_MEM:.*]] = fir.allocmem !fir.array<?xf32>
! CHECK: %[[A_BOX:.*]] = fir.embox %[[A_MEM]]
! CHECK: fir.store %[[A_BOX]] to %[[A]]#0

! SIMD-LABEL: func.func @_QPone_directive()
! SIMD: fir.allocmem !fir.array<?xf32>

subroutine several_directives(n)
  integer :: n
  real, allocatable :: x(:), y(:)
  real, pointer :: p
  print *, 'allocating'
  !$omp allocate(x) allocator(1)
  !$omp allocate(y) align(32)
  !$omp allocate allocator(4)
  allocate(x(n), y(n), p)
end subroutine

! CHECK-LABEL: func.func @_QPseveral_directives(
! CHECK: %[[P:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFseveral_directivesEp")
! CHECK: %[[X:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFseveral_directivesEx")
! CHECK: %[[Y:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFseveral_directivesEy")
! CHECK: %[[X_MEM:.*]] = fir.allocmem !fir.array<?xf32>
! CHECK: %[[X_BOX:.*]] = fir.embox %[[X_MEM]]
! CHECK: fir.store %[[X_BOX]] to %[[X]]#0
! CHECK: %[[Y_MEM:.*]] = fir.allocmem !fir.array<?xf32>
! CHECK: %[[Y_BOX:.*]] = fir.embox %[[Y_MEM]]
! CHECK: fir.store %[[Y_BOX]] to %[[Y]]#0
! CHECK: %[[P_BOX:.*]] = fir.convert %[[P]]#0
! CHECK: fir.call @_FortranAPointerAllocate(%[[P_BOX]],

! SIMD-LABEL: func.func @_QPseveral_directives(
! SIMD: fir.allocmem !fir.array<?xf32>
! SIMD: fir.allocmem !fir.array<?xf32>
! SIMD: fir.call @_FortranAPointerAllocate(

subroutine saved_list_item
  real, allocatable, save :: s(:)
  print *, 'allocating'
  !$omp allocate(s) allocator(1)
  allocate(s(5))
end subroutine

! CHECK-LABEL: func.func @_QPsaved_list_item()
! CHECK: %[[S_ADDR:.*]] = fir.address_of(@_QFsaved_list_itemEs)
! CHECK: %[[S:.*]]:2 = hlfir.declare %[[S_ADDR]]
! CHECK: %[[S_MEM:.*]] = fir.allocmem !fir.array<?xf32>
! CHECK: %[[S_BOX:.*]] = fir.embox %[[S_MEM]]
! CHECK: fir.store %[[S_BOX]] to %[[S]]#0

! SIMD-LABEL: func.func @_QPsaved_list_item()
! SIMD: fir.allocmem !fir.array<?xf32>
