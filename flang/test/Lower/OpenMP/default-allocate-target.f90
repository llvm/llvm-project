! Test lowering of ALLOCATE/DEALLOCATE with -fopenmp-default-allocate=target.
! In host code, plain allocatables are allocated and deallocated through the
! Fortran runtime, after selecting the OpenMP target memory allocator (index 5)
! for the descriptor. This includes the host version of declare target
! procedures and of target regions. Target device code, pointers, and
! allocatable function results (which are freed inline by the caller) are not
! affected.

! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-default-allocate=target %s -o - \
! RUN:   | FileCheck %s --check-prefixes=CHECK,OMP,HOST
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-is-target-device \
! RUN:   -fopenmp-default-allocate=target %s -o - \
! RUN:   | FileCheck %s --check-prefixes=CHECK,OMP,INLINE
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-default-allocate=host %s -o - \
! RUN:   | FileCheck %s --check-prefixes=CHECK,OMP,INLINE
! Without -fopenmp, the option is ignored.
! RUN: %flang_fc1 -emit-hlfir -fopenmp-default-allocate=target %s -o - \
! RUN:   | FileCheck %s --check-prefixes=CHECK,INLINE

! CHECK-LABEL: func.func @_QPalloc_scalar(
! HOST-NOT:      fir.allocmem
! HOST:          %[[POS:.*]] = arith.constant 5 : i32
! HOST-NEXT:     %[[BOX:.*]] = fir.convert %{{.*}} : (!fir.ref<!fir.box<!fir.heap<f32>>>) -> !fir.ref<!fir.box<none>>
! HOST-NEXT:     fir.call @_FortranAOpenMPAllocatableSetAllocIdx(%[[BOX]], %[[POS]]) {{.*}}: (!fir.ref<!fir.box<none>>, i32) -> ()
! HOST:          fir.call @_FortranAAllocatableAllocate(
! HOST:          fir.call @_FortranAAllocatableDeallocate(
! HOST-NOT:      fir.freemem
! INLINE-NOT:    _FortranAOpenMPAllocatableSetAllocIdx
! INLINE:        fir.allocmem f32
! INLINE:        fir.freemem
subroutine alloc_scalar()
  !$omp declare target
  real, allocatable :: x
  allocate(x)
  deallocate(x)
end subroutine

! CHECK-LABEL: func.func @_QPalloc_source(
! HOST:          %[[POS1:.*]] = arith.constant 5 : i32
! HOST-NEXT:     %[[BOX1:.*]] = fir.convert %{{.*}} : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>) -> !fir.ref<!fir.box<none>>
! HOST-NEXT:     fir.call @_FortranAOpenMPAllocatableSetAllocIdx(%[[BOX1]], %[[POS1]])
! HOST:          fir.call @_FortranAAllocatableAllocateSource(
! HOST:          %[[POS2:.*]] = arith.constant 5 : i32
! HOST-NEXT:     %[[BOX2:.*]] = fir.convert %{{.*}} : (!fir.ref<!fir.box<!fir.heap<f32>>>) -> !fir.ref<!fir.box<none>>
! HOST-NEXT:     fir.call @_FortranAOpenMPAllocatableSetAllocIdx(%[[BOX2]], %[[POS2]])
! HOST:          fir.call @_FortranAAllocatableAllocateSource(
! HOST-NOT:      fir.freemem
! INLINE-NOT:    _FortranAOpenMPAllocatableSetAllocIdx
! INLINE:        fir.call @_FortranAAllocatableAllocateSource(
! INLINE:        fir.call @_FortranAAllocatableAllocateSource(
! INLINE:        fir.freemem
subroutine alloc_source(a)
  !$omp declare target
  real :: a
  real, allocatable :: x1(:), x2
  allocate(x1(10), x2, source=a)
end subroutine

! CHECK-LABEL: func.func @_QPalloc_pointer(
! CHECK-NOT:     _FortranAOpenMPAllocatableSetAllocIdx
! CHECK:         fir.call @_FortranAPointerAllocate(
! CHECK-NOT:     _FortranAOpenMPAllocatableSetAllocIdx
subroutine alloc_pointer()
  !$omp declare target
  real, pointer :: p(:)
  allocate(p(10))
end subroutine

! CHECK-LABEL: func.func @_QPalloc_result(
! CHECK-NOT:     _FortranAOpenMPAllocatableSetAllocIdx
! CHECK:         fir.allocmem !fir.array<?xf32>
! CHECK-NOT:     _FortranAOpenMPAllocatableSetAllocIdx
function alloc_result(n) result(r)
  !$omp declare target
  integer :: n
  real, allocatable :: r(:)
  allocate(r(n))
  r = 0.0
end function

! CHECK-LABEL: func.func @_QPalloc_in_target(
! OMP:           omp.target
! HOST-NOT:      fir.allocmem
! HOST:          fir.call @_FortranAOpenMPAllocatableSetAllocIdx(
! HOST:          fir.call @_FortranAAllocatableAllocate(
! HOST:          fir.call @_FortranAAllocatableDeallocate(
! HOST-NOT:      fir.freemem
! INLINE-NOT:    _FortranAOpenMPAllocatableSetAllocIdx
! INLINE:        fir.allocmem !fir.array<?xi32>
! INLINE:        fir.freemem
subroutine alloc_in_target()
  !$omp target
  block
    integer, allocatable :: y(:)
    allocate(y(10))
    deallocate(y)
  end block
  !$omp end target
end subroutine
