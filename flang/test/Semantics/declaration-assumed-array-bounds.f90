! RUN: %python %S/test_errors.py %s %flang_fc1 -Wsaved-local-in-spec-expr
module impure_bounds
contains
  impure integer function impf()
    impf = 1
  end function
  impure function impureZeroSize() result(r)
    integer :: r(0)
  end function
  impure function impureNonZero() result(r)
    integer :: r(2)
  end function
end module
! Rank-1 integer function result used as assumed-shape lower bounds.
module assumed_getter
contains
  pure function get_bounds() result(r)
    integer :: r(2)
    r = [8, 9]
  end function
  subroutine func_return_bound(from_func)
    ! Function result (rank-1 integer array) as assumed-shape lower bounds
    integer :: from_func(get_bounds():)
  end subroutine
end module
! Rank-1 integer PARAMETER array to be USE-associated as assumed-shape bounds.
module assumed_provider
  implicit none
  integer, parameter :: dims(3) = [5, 5, 5]
end module
program main
  implicit none
contains
  subroutine good(x, y, z, dim_a, scalar1, scalar2)
    integer :: dim_a(1)
    !valid cases
    !simple rank-1 integer array reference
    integer :: x(dim_a:)
    !rank-1 integer array + scalar = rank-1 integer array
    integer :: y(dim_a + 2:)
    !rank-1 integer array via array constructor literal, with some non-const values
    integer :: z([1,2,dim_a(1) + x(dim_a(1))]:)
    !rank-1 zero sized array is valid and should declare a scalar
    integer :: scalar1([integer::]:)
    integer :: empty_arr(0) = [integer::]
    !PORTABILITY: specification expression refers to local object 'empty_arr' (initialized and saved) [-Wsaved-local-in-spec-expr]
    integer :: scalar2(empty_arr:)
  end subroutine

  subroutine bad(x, y, z, dim1_assumed, dim2_assumed)
    integer :: dim3(3, 3, 3)
    integer :: dim1_assumed(:)
    integer :: dim2_assumed(:,:)
    ! invalid cases:
    !ERROR: Rank-1 integer array used as lower bounds in DECLARATION must have constant size
    integer :: x(dim1_assumed:)
    !ERROR: Integer array used as lower bounds in DECLARATION must be rank-1 but is rank-3
    integer :: y(dim3:)
    ! A non-INTEGER lower-bounds array is rejected by the Integer<> type wrapper
    ! before the rank/constant-size checks are reached.
    !ERROR: Must have INTEGER type, but is REAL(4)
    integer :: z(dim2_assumed + 3.7:)
  end subroutine

  ! A bounds expression that is left out of the shape is still a specification
  ! expression and must be validated: the lone lower-bounds array of a
  ! zero-size (scalar) declaration, and the bounds of a DIMENSION attribute
  ! that an entity-decl's own array-spec overrides.
  subroutine dropped_bounds(c, g)
    use impure_bounds
    ! Zero-size bounds array -> scalar; the lower-bound expression (not its
    ! trivial empty-array value) is validated, catching the impure reference.
    !ERROR: Invalid specification expression: reference to impure function 'impurezerosize'
    real :: a(impureZeroSize():)
    ! Same, but the zero-size assumed bounds come from a DIMENSION attribute.
    !ERROR: Invalid specification expression: reference to impure function 'impurezerosize'
    real, dimension(impureZeroSize():) :: b
    ! A non-zero assumed-bounds DIMENSION overridden by the entity-decl's own
    ! array-spec: the overridden RankOneBoundElement bounds are still validated.
    !ERROR: Invalid specification expression: reference to impure function 'impurenonzero'
    real, dimension(impureNonZero():) :: c([1,2,3]:)
    ! The override path is the same for an ordinary (non-assumed, non-ROBE)
    ! invalid DIMENSION bound.
    !ERROR: Invalid specification expression: reference to impure function 'impf'
    real, dimension(impf():) :: d([1,2,3]:[2,3,4])
    ! The DIMENSION attribute applies to every entity-decl in the statement, so
    ! its bounds are validated once per entity, overridden or not.
    !ERROR: Invalid specification expression: reference to impure function 'impurezerosize'
    !ERROR: Invalid specification expression: reference to impure function 'impurezerosize'
    real, dimension(impureZeroSize():) :: e(5), f
    !ERROR: Invalid specification expression: reference to impure function 'impf'
    real, dimension([impf(), 2]:) :: g
    ! A zero-size (scalar) entity-decl array-spec also overrides the DIMENSION
    ! attribute, whose bounds must still be validated.
    !ERROR: Invalid specification expression: reference to impure function 'impf'
    real, dimension(impf():5) :: h([integer::]:)
    ! A duplicate DIMENSION attribute is an error even when one of them is a
    ! zero-size bounds array, which declares a scalar and so leaves the
    ! statement-level array-spec empty.
    !ERROR: Attribute 'DIMENSION' cannot be used more than once
    real, dimension([integer::]:), dimension(3) :: i
    !ERROR: Attribute 'DIMENSION' cannot be used more than once
    real, dimension(3), dimension([integer::]:) :: j([integer::]:)
  end subroutine

  ! The bounds of a zero-size (scalar) declaration are validated during
  ! declaration checking, when the scope is complete, not during name
  ! resolution: the later DATA statement makes 'kk' saved and initialized, and
  ! the zero-size case reports the same warning as the ordinary case.
  subroutine timing(zero, nonzero)
    integer :: kk(2)
    !PORTABILITY: specification expression refers to local object 'kk' (initialized and saved) [-Wsaved-local-in-spec-expr]
    integer :: zero(kk(1:0):)
    !PORTABILITY: specification expression refers to local object 'kk' (initialized and saved) [-Wsaved-local-in-spec-expr]
    integer :: nonzero(kk:)
    data kk / 5, 6 /
  end subroutine

  ! Array constructors produce rank-1 arrays, even when nested or built with an
  ! implied DO, so none of these is an error.  The references check the ranks.
  subroutine array_flatten(int, fff, ff, arr)
    integer, intent(in) :: int
    integer :: fff([int, int]:)
    integer :: ff([[int, [int, int]]]:)
    integer :: arr([(int+i, integer(8) :: i=1_8, 2_8)]:)
    fff(1, 1) = ff(1, 1, 1) + arr(1, 1)
  end subroutine

  ! The rank-1 lower bounds may also come from a DIMENSION attribute or
  ! statement.  The references check the ranks.
  subroutine dimension_forms(n, a, b, c)
    integer, intent(in) :: n(2)
    real, dimension(n:) :: a, b
    real :: c
    dimension c(n:)
    a(n(1), n(2)) = b(n(1), n(2)) + c(n(1), n(2))
  end subroutine

  ! The size of the bounds array must be constant, whatever makes it vary.
  subroutine nonconstant_size(n, bounds, rank_bounds, arr, arr2, arr3, arr4, arr5)
    integer, intent(in) :: n, bounds(:), rank_bounds(..)
    integer, parameter :: p(3) = [1, 2, 3]
    integer :: bounds2(n)
    !ERROR: Rank-1 integer array used as lower bounds in DECLARATION must have constant size
    integer :: arr(bounds:)
    !ERROR: Rank-1 integer array used as lower bounds in DECLARATION must have constant size
    integer :: arr2(bounds2:)
    !ERROR: Rank-1 integer array used as lower bounds in DECLARATION must have constant size
    integer :: arr3(rank_bounds:)
    ! A nonconstant upper bound or stride of an array section makes its size
    ! nonconstant.
    !ERROR: Rank-1 integer array used as lower bounds in DECLARATION must have constant size
    integer :: arr4(p(1:n:1):)
    !ERROR: Rank-1 integer array used as lower bounds in DECLARATION must have constant size
    integer :: arr5(p(1:1:n):)
  end subroutine

  ! The Integer<> type wrapper reports a non-INTEGER bounds array without
  ! aborting.
  subroutine type_errors(a2, a3, a5, a8, t1, t2)
    character(2), parameter :: ccc(2) = ["ab", "cd"]
    !ERROR: Must have INTEGER type, but is CHARACTER(KIND=1,LEN=2_8)
    integer :: a2(["ab", "cd"]:)
    !ERROR: Must have INTEGER type, but is CHARACTER(KIND=1,LEN=2_8)
    integer :: a3(ccc:)
    !ERROR: Must have INTEGER type, but is LOGICAL(4)
    integer :: a5([.true., .false.]:)
    !ERROR: No explicit type declared for 'undef'
    integer :: a8([1, undef]:)
    ! A comma-separated list is an assumed-shape-spec-list and is not rewritten
    ! to an assumed-shape-bounds-spec: each lower bound must be scalar.
    !ERROR: Must be a scalar value, but is a rank-1 array
    !ERROR: Must be a scalar value, but is a rank-1 array
    integer :: t1([1, 2]:, [3, 4]:)
    !ERROR: Must be a scalar value, but is a rank-1 array
    integer :: t2([1, 2]:, 3:)
  end subroutine

  ! An array declared with rank-1 lower bounds is an assumed-shape array and is
  ! subject to the usual restrictions on one.
  subroutine not_dummy()
    !ERROR: Assumed-shape array 'local' must be a dummy argument
    integer :: local([1, 2]:)
    !ERROR: Allocatable array 'al' must have deferred shape or assumed rank
    integer, allocatable :: al([1, 2]:)
    !ERROR: Array pointer 'pt' must have deferred shape or assumed rank
    integer, pointer :: pt([1, 2]:)
  end subroutine

  ! The rank-1 lower bounds give the array its rank, so an inquiry on it is
  ! validated by the ordinary DIM-range check, including a DIM that overflows
  ! signed 32-bit.  The base here (merge() with a LOGICAL mask) does not reduce
  ! to a per-element scalar, so each lower bound stays a rank-1 bound element.
  subroutine dim_checked(n, m, c, a)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real :: a(merge(n, m, c):)
    !ERROR: DIM=9 dimension is out of range for rank-2 array
    print *, size(a, 9)
    !ERROR: DIM=2147483648 dimension is out of range for rank-2 array
    print *, lbound(a, 2147483648_8)
    !ERROR: DIM=0 dimension must be positive
    print *, ubound(a, 0)
  end subroutine

  ! A constant bounds array is folded into per-dimension constant lower bounds
  ! at declaration, so a lower bound of 1 is recognized regardless of the
  ! (unknown) extent and LBOUND is a constant expression exactly as for a(1:,1:)
  ! (a kind of -1 would be rejected).
  subroutine lbound_constant_base(a, b)
    integer, parameter :: ones(2) = 1
    real :: a(ones:), b([1, 1]:)
    integer, parameter :: la = lbound(a, 1), lb2 = lbound(b, 2)
    integer(kind=merge(4, -1, la == 1 .and. lb2 == 1)) :: ok
    ok = 0
  end subroutine

  ! USE-associated rank-1 integer parameter array as assumed-shape lower bounds.
  subroutine use_assoc(arr_ua)
    use assumed_provider, only: dims
    integer :: arr_ua(dims:)
  end subroutine

  ! Vector subscripts and array slices that yield rank-1 constant-size arrays are
  ! valid as assumed-shape lower bounds.
  subroutine subscripts_and_slices(vs, sl)
    integer, parameter :: p(3) = [5, 6, 7]
    ! Vector subscript producing a rank-1 constant-size array of bounds
    integer :: vs(p([1,3]):)
    ! Array slice producing a rank-1 constant-size array of bounds
    integer :: sl(p(1:3:2):)
  end subroutine

  ! The rank implied by the bounds array's constant size is subject to the
  ! maximum supported rank, and must not overflow when narrowed.
  subroutine maxrank_and_overflow(maxrank)
    ! A rank exactly at the maximum (15) is valid.
    integer, parameter :: b15(15) = 0
    integer :: maxrank(b15:)
    ! One past the maximum is rejected.
    integer, parameter :: b16(16) = 0
    !ERROR: DECLARATION rank-1 integer array bound(s) imply rank 16, which is greater than the maximum supported rank 15
    integer :: maxrank_n(b16:)
    ! A rank between the maximum and 32-bit overflow is rejected gracefully.
    integer :: n(2147483648_8) !2^31
    !ERROR: DECLARATION rank-1 integer array bound(s) imply rank 2147483648, which is greater than the maximum supported rank 15
    integer :: too_big(n:)
  end subroutine
end program
