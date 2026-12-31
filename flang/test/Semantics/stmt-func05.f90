! RUN: %python %S/test_errors.py %s %flang_fc1
! A statement function dummy argument takes its type from the entity of the
! same name in the enclosing scope, which cannot be assumed-type.

! An IMPLICIT mapping can give the statement function dummy assumed type
! without creating a same-named entity in the containing scope.
subroutine implicit_assumed_type
  implicit type(*) (a)
  integer :: f
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  f(a) = 1
end subroutine

! A reference with an assumed-type actual previously reached an assertion
! in statement-function lowering.
subroutine implicit_assumed_type_reference(a, c)
  implicit type(*) (x)
  type(*) :: a
  integer :: c, f
  !ERROR: Statement function dummy argument 'x' cannot have assumed type
  f(x) = 1
  c = f(a)
end subroutine

subroutine implicit_assumed_type_second_dummy(a, c)
  implicit type(*) (x)
  type(*) :: a
  integer :: i, c, f
  !ERROR: Statement function dummy argument 'x' cannot have assumed type
  f(i, x) = i
  c = f(1, a)
end subroutine

! Implicit mappings are inherited by internal procedures, even though
! same-named host entities are hidden by statement function dummy names.
subroutine inherited_implicit_assumed_type
  implicit type(*) (x)
contains
  subroutine inner
    integer :: f
    !ERROR: Statement function dummy argument 'x' cannot have assumed type
    f(x) = 1
  end subroutine
end subroutine

! Explicit declarations override the implicit mapping.
subroutine explicit_type_overrides_mapping
  implicit type(*) (a)
  integer :: a, f
  f(a) = a + 1
end subroutine

! Keep the non-scalar diagnostic ahead of the assumed-type diagnostic.
subroutine implicit_assumed_type_rank(x)
  implicit type(*) (x)
  type(*) :: x(..)
  integer :: f
  !ERROR: The name 'x' of a statement function dummy argument may not be the same as an accessible name unless that name is a scalar variable
  f(x) = 1
end subroutine

! Definition only.
subroutine s1(a)
  type(*) :: a
  integer :: func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
end subroutine

! Attribute statements must not make a hidden host dummy supply the type
! of a statement function dummy argument.
subroutine attribute_implicit_type(a)
  volatile :: a
  real :: f
  f(a) = a + 1.0
end subroutine

! An attribute alone declares no type under IMPLICIT NONE.
!ERROR: No explicit type declared for 'a'
subroutine attribute_implicit_none(a)
  implicit none
  volatile :: a
  real :: f
  !ERROR: No explicit type declared for 'a'
  f(a) = 1.0
end subroutine

subroutine hidden_host_volatile(a)
  type(*), optional :: a
contains
  subroutine inner
    volatile :: a
    real :: f
    f(a) = a + 1.0
    print *, f(2.0)
  end subroutine
end subroutine

subroutine hidden_host_asynchronous(a)
  type(*) :: a
contains
  subroutine inner
    asynchronous :: a
    real :: f
    f(a) = a + 1.0
    print *, f(2.0)
  end subroutine
end subroutine

! IMPLICIT NONE is inherited by the internal procedure. The hidden host
! declaration cannot provide a type for either local entity named a.
subroutine hidden_host_implicit_none(a)
  implicit none
  type(*) :: a
contains
  subroutine inner
    !ERROR: No explicit type declared for 'a'
    volatile :: a
    real :: f
    !ERROR: No explicit type declared for 'a'
    f(a) = 1.0
  end subroutine
end subroutine

subroutine hidden_host_explicit_implicit_none(a)
  type(*) :: a
contains
  subroutine inner
    implicit none
    !ERROR: No explicit type declared for 'a'
    asynchronous :: a
    real :: f
    !ERROR: No explicit type declared for 'a'
    f(a) = 1.0
  end subroutine
end subroutine

! An explicit local type declaration makes the hidden-name case valid even
! under IMPLICIT NONE.
subroutine hidden_host_explicit_type(a)
  implicit none
  type(*) :: a
contains
  subroutine inner
    volatile :: a
    real :: a, f
    f(a) = a + 1.0
    print *, f(2.0)
  end subroutine
end subroutine

! Without a statement function dummy name, attribute statements continue
! to apply to host-associated entities.
subroutine visible_host_volatile(a)
  implicit none
  integer :: a
contains
  subroutine inner
    volatile :: a
    print *, a
  end subroutine
end subroutine

! An array element assignment is not a statement function and must not hide
! the host name used as its subscript.
subroutine array_assignment_host(a)
  implicit none
  integer :: a
contains
  subroutine inner
    volatile :: a
    real :: f(10)
    f(a) = 1.0
  end subroutine
  subroutine dimension_attribute
    asynchronous :: a
    real, dimension(10) :: f
    f(a) = 1.0
  end subroutine
  subroutine dimension_statement
    volatile :: a
    real :: f
    dimension :: f(10)
    f(a) = 1.0
  end subroutine
  subroutine allocatable_statement
    volatile :: a
    real :: f
    allocatable :: f(:)
    f(a) = 1.0
  end subroutine
  subroutine pointer_statement
    asynchronous :: a
    real :: f
    pointer :: f(:)
    f(a) = 1.0
  end subroutine
  subroutine target_statement
    volatile :: a
    real :: f
    target :: f(10)
    f(a) = 1.0
  end subroutine
end subroutine

! Host arrays must be classified as assignment targets before deciding
! whether the subscript name hides a host entity.
subroutine host_array_assignment(a, f)
  implicit none
  integer :: a
  real :: f(10)
contains
  subroutine volatile_subscript
    volatile :: a
    f(a) = 1.0
  end subroutine
  subroutine asynchronous_subscript
    asynchronous :: a
    f(a) = 1.0
  end subroutine
end subroutine

! COMMON creates an object symbol before the array shape is resolved.
subroutine common_array_assignment(a)
  implicit none
  integer :: a
contains
  subroutine volatile_subscript
    real :: f
    common /volatile_array/ f(10)
    volatile :: a
    f(a) = 1.0
  end subroutine
  subroutine asynchronous_subscript
    real :: f
    common /asynchronous_array/ f(10)
    asynchronous :: a
    f(a) = 1.0
  end subroutine
end subroutine

! A local scalar declaration can shadow a host array with a statement
! function, so its dummy name still hides the host entity.
subroutine local_function_hides_host_array(a, f)
  implicit none
  integer :: a
  real :: f(10)
contains
  subroutine volatile_dummy
    volatile :: a
    real :: a, f
    f(a) = a + 1.0
    print *, f(2.0)
  end subroutine
  subroutine asynchronous_dummy
    asynchronous :: a
    real :: a, f
    f(a) = a + 1.0
    print *, f(2.0)
  end subroutine
end subroutine

! Explicit IMPORT still prohibits hiding, even when an attribute statement
! has entered a host-associated symbol in the internal procedure.
subroutine imported_host_attribute(a)
  type(*) :: a
contains
  subroutine only_import
    import, only: a
    volatile :: a
    real :: f
    !ERROR: 'a' from host may not be hidden by a statement function dummy argument
    f(a) = 1.0
  end subroutine
  subroutine all_import
    import, all
    asynchronous :: a
    real :: f
    !ERROR: 'a' from host may not be hidden by a statement function dummy argument
    f(a) = 1.0
  end subroutine
end subroutine

subroutine s2(a)
  integer :: a
  integer :: c
  real :: func
  func(a) = 1
  c = func(a)
end subroutine

! Definition plus reference: one error, nothing about the reference.
subroutine s3(a, c)
  type(*) :: a
  integer :: c
  integer :: func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
  c = func(a)
end subroutine

! IMPLICIT NONE: still exactly one error.
subroutine s4(a, c)
  implicit none
  type(*) :: a
  integer :: c, func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(a) = 1
  c = func(42)
end subroutine

! The assumed-type name is the second dummy.
subroutine s5(a, c)
  type(*) :: a
  integer :: i, c, func
  !ERROR: Statement function dummy argument 'a' cannot have assumed type
  func(i, a) = i
  c = func(1, a)
end subroutine

! Assumed-rank host: exactly one error.
subroutine s6(b)
  type(*) :: b(..)
  integer :: func
  !ERROR: The name 'b' of a statement function dummy argument may not be the same as an accessible name unless that name is a scalar variable
  func(b) = 1
end subroutine

! The TYPE(*) entity belongs to the host of an internal procedure: the
! statement function dummy makes it inaccessible there (F2023 19.5.1.4 p2
! item (11)), so the dummy is implicitly typed and there is no error.
subroutine s7(a)
  type(*) :: a
contains
  subroutine inner
    integer :: func
    func(a) = 1
  end subroutine
end subroutine
