! RUN: %python %S/test_errors.py %s %flang_fc1
! Rank-1 integer array lower bounds in a pointer assignment statement:
!   data-pointer-object ( lower-bounds-expr : ) => data-target
! F2023 C1021 If lower-bounds-expr appears in a pointer-assignment-stmt but
! not upper-bounds-expr, it shall be a rank-one array of constant size equal to
! the rank of data-pointer-object.
module bounds_provider
  implicit none
  integer, parameter :: lower_param(2) = [0, 0]
end module

program main
  use bounds_provider
  implicit none
  type :: has_pointer
    real, pointer :: p(:,:)
  end type
  real, pointer, dimension(:) :: x, y, z
  real, pointer, dimension(:,:) :: xx, yy
  type(has_pointer) :: obj
  integer :: rank2_const_size_arr(1,1)
  integer, allocatable :: rank2_nonconst_size_arr(:,:)
  integer :: l_s = 1, l_a1(1) = [1], l_a2(2) = [2,2]
  integer, allocatable :: nonconst_size_arr(:)
  allocate(x(4:9))
  allocate(xx(4:9, 4:9))

  ! Valid cases, expecting no errors
  ! Rank-1 integer array reference
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  y(l_a1:) => x
  ! Rank-1 integer array expression
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  z(l_a1 * 2 + 1:) => x
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  yy(l_a2:) => xx
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  yy(l_a2 * 2 + 1:) => xx
  ! Rank-1 integer array via array constructor, with a non-constant value
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  yy([0, l_s]:) => xx
  ! USE-associated named constant
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  yy(lower_param:) => xx
  ! Data pointer component
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  obj%p(l_a2:) => xx

  ! Scalar lower bounds are still a bounds-spec-list
  y(l_s:) => x
  yy(l_s:, 2:) => xx

  ! Invalid cases
  ! Size mismatch
  !ERROR: Pointer 'y' has rank 1 but the number of bounds specified is 2
  y(l_s:, l_s:) => x
  ! Checking that we don't reuse the error message from bounds-spec-list (above)
  ! for bounds-bounds-spec
  !future_ERROR: Pointer 'y' has rank 1 but the extent of bounds array is 2
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  y(l_a2:) => x

  !future_ERROR: Rank-1 integer array used as lower bounds in POINTER-ASSIGNMENT must have constant size
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  y(nonconst_size_arr:) => x
  !future_ERROR: Integer array used as lower bounds in POINTER-ASSIGNMENT must be rank-1 but is rank-2
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  y(rank2_const_size_arr:) => x
  !future_ERROR: Integer array used as lower bounds in POINTER-ASSIGNMENT must be rank-1 but is rank-2
  !future_ERROR: Rank-1 integer array used as lower bounds in POINTER-ASSIGNMENT must have constant size
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  y(rank2_nonconst_size_arr:) => x
  !ERROR: Must have INTEGER type, but is REAL(4)
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  y([1.2]:) => x

  ! Test that any comma list is parsed as a bounds-spec-list and not rewritten
  ! to a BoundsBoundsSpec, giving error messages expecting scalar integers
  !ERROR: Must be a scalar value, but is a rank-1 array
  !ERROR: Must be a scalar value, but is a rank-1 array
  yy(l_a2:, l_a2:) => xx

  ! Bounds remapping with rank-1 integer arrays is a separate form,
  ! ( lower-bounds-expr : upper-bounds-expr ), and is rewritten to a
  ! BoundsRemappingBoundsSpec instead
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(l_a2:l_a2 + 2) => x
end program
