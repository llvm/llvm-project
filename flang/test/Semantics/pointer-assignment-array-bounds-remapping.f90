! RUN: %python %S/test_errors.py %s %flang_fc1
! Rank-1 integer array bounds remapping in a pointer assignment statement:
!   data-pointer-object ( lower-bounds-expr : upper-bounds-expr ) => data-target
! F2023 C1020 If lower-bounds-expr and upper-bounds-expr appear, at least one
! shall be a rank-one array of constant size equal to the rank of
! data-pointer-object.
module bounds_provider
  implicit none
  integer, parameter :: lower_param(2) = [0, 0], upper_param(2) = [1, 2]
end module

program main
  use bounds_provider
  implicit none
  type :: has_pointer
    real, pointer :: p(:,:)
  end type
  real, pointer, dimension(:) :: x, y
  real, pointer, dimension(:,:) :: yy
  real, target :: t2(10,10)
  type(has_pointer) :: obj
  integer :: rank2_const_size_arr(1,1)
  integer, allocatable :: rank2_nonconst_size_arr(:,:)
  integer :: l_s = 1, u_s = 6
  integer :: l_a1(1) = [1], u_a1(1) = [6]
  integer :: l_a2(2) = [1,1], u_a2(2) = [2,3]
  integer, allocatable :: nonconst_size_arr(:)
  allocate(x(36))

  ! Valid cases, expecting no errors
  ! Rank-1 integer array references
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  y(l_a1:u_a1) => x
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(l_a2:u_a2) => x
  ! Rank-1 integer array expressions
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(l_a2 * 2 - 1:u_a2 + 1) => x
  ! A scalar bound applies to every dimension
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(l_s:u_a2) => x
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(l_a2:u_s) => x
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(1:u_a2) => x
  ! Rank-1 integer array via array constructor, with a non-constant value
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy([0, l_s]:[5, u_s]) => x
  ! USE-associated named constants
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(lower_param:upper_param) => x
  ! Data pointer component
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  obj%p(l_a2:u_a2) => x

  ! Scalar bounds are still a bounds-remapping-list
  y(l_s:u_s) => x
  yy(l_s:u_s, 1:2) => x

  ! Invalid cases
  ! Size mismatch with the rank of the pointer
  !ERROR: Pointer 'y' has rank 1 but the number of bounds specified is 2
  y(l_s:u_s, 1:2) => x
  ! Checking that we don't reuse the error message from bounds-remapping-list
  ! (above) for bounds-remapping-bounds-spec
  !future_ERROR: Pointer 'y' has rank 1 but the extent of bounds array is 2
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  y(l_a2:u_a2) => x
  !future_ERROR: Pointer 'y' has rank 1 but the extent of bounds array is 2
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  y(l_s:u_a2) => x
  ! Lower and upper bounds of different sizes
  !future_ERROR: POINTER-ASSIGNMENT bounds integer rank-1 arrays must have the same size; lower bounds has 1 elements, upper bounds has 2 elements
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(l_a1:u_a2) => x

  !future_ERROR: Rank-1 integer array used as lower bounds in POINTER-ASSIGNMENT must have constant size
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(nonconst_size_arr:u_a2) => x
  !future_ERROR: Rank-1 integer array used as upper bounds in POINTER-ASSIGNMENT must have constant size
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(1:nonconst_size_arr) => x
  !future_ERROR: Integer array used as lower bounds in POINTER-ASSIGNMENT must be rank-1 but is rank-2
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(rank2_const_size_arr:u_a2) => x
  !future_ERROR: Integer array used as upper bounds in POINTER-ASSIGNMENT must be rank-1 but is rank-2
  !future_ERROR: Rank-1 integer array used as upper bounds in POINTER-ASSIGNMENT must have constant size
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(1:rank2_nonconst_size_arr) => x
  !ERROR: Must have INTEGER type, but is REAL(4)
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy([1.5, 2.5]:u_a2) => x
  !ERROR: Must have INTEGER type, but is REAL(4)
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(1:[1.5, 2.5]) => x

  ! The other checks of the pointer assignment still run
  !ERROR: Pointer bounds remapping target must have rank 1 or be simply contiguous
  !ERROR: not yet implemented: rank-1 integer array bounds remapping in pointer assignment
  yy(l_a2:u_a2) => t2(::2, :)

  ! Test that any comma list is parsed as a bounds-remapping-list and not
  ! rewritten to a BoundsRemappingBoundsSpec, giving error messages expecting
  ! scalar integers
  !ERROR: Must be a scalar value, but is a rank-1 array
  !ERROR: Must be a scalar value, but is a rank-1 array
  yy(l_a1:u_s, 1:u_a1) => x

  ! Lower bounds alone with a rank-1 integer array is a separate form,
  ! ( lower-bounds-expr : ), and is rewritten to a BoundsBoundsSpec instead
  !ERROR: not yet implemented: rank-1 integer array lower bounds in pointer assignment
  y(l_a1:) => x
end program
