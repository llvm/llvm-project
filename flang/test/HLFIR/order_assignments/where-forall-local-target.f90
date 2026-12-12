! Test that a POINTER access conflicts with an access to a local TARGET
! variable in WHERE and FORALL scheduling (llvm-project issue 248270).

! RUN: bbc -o - -pass-pipeline="builtin.module(lower-hlfir-ordered-assignments)" --debug-only=flang-ordered-assignment -flang-dbg-order-assignment-schedule-only %s 2>&1 | FileCheck %s
! REQUIRES: asserts

subroutine where_rhs_pointer(msk)
  logical :: msk(4)
  integer, target :: t(4)
  integer, pointer :: p(:)
  p => t(4:1:-1)
  where (msk) t = p
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QPwhere_rhs_pointer ------------
!CHECK-NEXT: conflicting arrays:{{.*}} and {{.*}}
!CHECK-NEXT: run 1 save    : where/region_assign1/rhs
!CHECK-NEXT: run 2 evaluate: where/region_assign1

subroutine forall_rhs_pointer(msk)
  logical :: msk(4)
  integer, target :: t(4)
  integer, pointer :: p(:)
  integer :: i
  p => t(4:1:-1)
  forall (i = 1:4, msk(i)) t(i) = p(i)
end subroutine
!CHECK-LABEL: ------------ scheduling forall in _QPforall_rhs_pointer ------------
!CHECK-NEXT: conflict: R/W: {{.*}} W:{{.*}}
!CHECK-NEXT: run 1 save    : forall/forall_mask1/region_assign1/rhs
!CHECK-NEXT: run 2 evaluate: forall/forall_mask1/region_assign1

subroutine forall_mask_pointer()
  integer, target :: t(3)
  integer, pointer :: p(:)
  integer :: i
  p => t
  forall (i = 1:3, p(4 - i) == 0) t(i) = 1
end subroutine
!CHECK-LABEL: ------------ scheduling forall in _QPforall_mask_pointer ------------
!CHECK-NEXT: conflict: R/W: {{.*}} W:{{.*}}
!CHECK-NEXT: run 1 save    : forall/forall_mask1/mask
!CHECK-NEXT: run 2 evaluate: forall/forall_mask1/region_assign1

subroutine forall_lhs_pointer()
  integer, target :: t(3)
  integer, pointer :: p(:)
  integer :: i
  p => t
  forall (i = 1:3, t(4 - i) == 0) p(i) = 1
end subroutine
!CHECK-LABEL: ------------ scheduling forall in _QPforall_lhs_pointer ------------
!CHECK-NEXT: conflict: R/W: {{.*}} W:{{.*}}
!CHECK-NEXT: run 1 save    : forall/forall_mask1/mask
!CHECK-NEXT: run 2 evaluate: forall/forall_mask1/region_assign1

! The TARGET variable and the POINTER are host associated.
subroutine where_rhs_pointer_host()
  integer, target :: t(4)
  integer, pointer :: p(:)
  logical :: m(4)
  p => t(4:1:-1)
  call inner(m)
contains
  subroutine inner(msk)
    logical :: msk(4)
    where (msk) t = p
  end subroutine
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QFwhere_rhs_pointer_hostPinner ------------
!CHECK-NEXT: conflicting arrays:{{.*}} and {{.*}}
!CHECK-NEXT: run 1 save    : where/region_assign1/rhs
!CHECK-NEXT: run 2 evaluate: where/region_assign1

! The elements of the vector subscripted CHARACTER array are not loaded:
! they are read where they are yielded.
subroutine where_rhs_pointer_vector_subscript(msk, idx)
  logical :: msk(4)
  integer :: idx(4)
  character(4), target :: t(4)
  character(4), pointer :: p(:)
  p => t
  where (msk) t = p(idx)
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QPwhere_rhs_pointer_vector_subscript ------------
!CHECK-NEXT: conflict: R/W: {{.*}} W:{{.*}}
!CHECK-NEXT: run 1 save    : where/region_assign1/rhs
!CHECK-NEXT: run 2 evaluate: where/region_assign1

! A local variable without TARGET cannot be associated with the POINTER.
subroutine where_rhs_pointer_no_target(msk, x)
  logical :: msk(4)
  integer, target :: x(4)
  integer :: t(4)
  integer, pointer :: p(:)
  p => x
  where (msk) t = p
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QPwhere_rhs_pointer_no_target ------------
!CHECK-NEXT: run 1 evaluate: where/region_assign1

! Distinct TARGET variables that are not accessed via a POINTER do not
! conflict if one of them is local.
subroutine where_local_targets()
  integer, target :: a(4), b(4), c(4)
  where (a > 0) b = c
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QPwhere_local_targets ------------
!CHECK-NEXT: run 1 evaluate: where/region_assign1

subroutine where_local_and_dummy_targets(msk, d)
  logical :: msk(4)
  integer, target :: t(4), d(4)
  where (msk) t = d
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QPwhere_local_and_dummy_targets ------------
!CHECK-NEXT: run 1 evaluate: where/region_assign1

subroutine where_local_and_saved_targets(msk)
  logical :: msk(4)
  integer, target :: t(4)
  integer, target, save :: s(4)
  where (msk) t = s
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QPwhere_local_and_saved_targets ------------
!CHECK-NEXT: run 1 evaluate: where/region_assign1

subroutine where_local_and_host_targets()
  integer, target :: h(4)
  logical :: m(4)
  call inner(m)
contains
  subroutine inner(msk)
    logical :: msk(4)
    integer, target :: t(4)
    where (msk) t = h
  end subroutine
end subroutine
!CHECK-LABEL: ------------ scheduling where in _QFwhere_local_and_host_targetsPinner ------------
!CHECK-NEXT: run 1 evaluate: where/region_assign1
