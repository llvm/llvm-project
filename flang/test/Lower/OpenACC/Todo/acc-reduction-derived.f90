! RUN: split-file %s %t
! RUN: %not_todo_cmd bbc -fopenacc -emit-hlfir %t/array.f90 -o - 2>&1 | FileCheck %s --check-prefix=ARRAY
! RUN: %not_todo_cmd bbc -fopenacc -emit-hlfir %t/allocatable.f90 -o - 2>&1 | FileCheck %s --check-prefix=ALLOC

!--- array.f90
! Implementation limitation: reductions on arrays of derived type require
! strided per-member reductions, which are not yet supported in lowering.
! ARRAY: not yet implemented: reduction on array of derived type
subroutine test_derived_array()
  type :: t
    real :: x
  end type
  type(t) :: s(10)
  integer :: i

  !$acc parallel loop reduction(+:s)
  do i = 1, 10
    s(i)%x = s(i)%x + 1.0
  end do
end subroutine

!--- allocatable.f90
! Implementation limitation (not an OpenACC spec restriction): allocatable and
! pointer members of a supported datatype are permitted, but lowering does not
! yet handle descriptor-backed member reductions.
! ALLOC: not yet implemented: reduction on derived type with allocatable or pointer member
subroutine test_derived_alloc()
  type :: t
    real, allocatable :: x
  end type
  type(t) :: s
  integer :: i

  !$acc parallel loop reduction(+:s)
  do i = 1, 10
    s%x = s%x + 1.0
  end do
end subroutine
