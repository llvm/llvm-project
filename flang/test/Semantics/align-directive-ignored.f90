! RUN: %python %S/test_errors.py %s %flang_fc1 -Werror
! RUN: %flang_fc1 -fsyntax-only -Werror -Wno-ignored-directive %s
! RUN: %flang_fc1 -fsyntax-only -w %s
! RUN: %flang_fc1 -emit-hlfir -w -o /dev/null %s
! Until lowering honors !DIR$ ALIGN, every object named by an accepted
! directive gets exactly one "not yet implemented" warning, forms the parser
! does not recognize as ALIGN keep the unrecognized-directive warning, nothing
! is an error, and every warning belongs to -Wignored-directive.

! A directive outside every program unit is ignored with a warning as well.
!WARNING: !DIR$ ALIGN directive is ignored because it is not in a program unit [-Werror,-Wignored-directive]
!dir$ attributes align : 64 :: outside

subroutine s(n)
  integer :: n
  !dir$ align(64) :: a, b
  !dir$ attributes align : 32 :: c
  !dir$ align(16) d
  ! Forms the parser does not recognize as ALIGN: the COMMON-block forms, an
  ! attribute list, a missing value separator, a named constant, a kind suffix
  ! and a bare ALIGN.
  !WARNING: Unrecognized compiler directive was ignored [-Werror,-Wignored-directive]
  !dir$ attributes align : 64 :: /cb/
  !WARNING: Unrecognized compiler directive was ignored [-Werror,-Wignored-directive]
  !dir$ align(64) /cb/
  !WARNING: Unrecognized compiler directive was ignored [-Werror,-Wignored-directive]
  !dir$ attributes align : 64, dllexport :: a
  !WARNING: Unrecognized compiler directive was ignored [-Werror,-Wignored-directive]
  !dir$ attributes align 64 :: a
  !WARNING: Unrecognized compiler directive was ignored [-Werror,-Wignored-directive]
  !dir$ align(n) :: a
  !WARNING: Unrecognized compiler directive was ignored [-Werror,-Wignored-directive]
  !dir$ align(64_8) :: a
  !WARNING: Unrecognized compiler directive was ignored [-Werror,-Wignored-directive]
  !dir$ align
  ! !DEC$ lines are plain comments.
  !dec$ attributes align : 64 :: a
  !WARNING: !DIR$ ALIGN on 'a' is not yet implemented and was ignored [-Werror,-Wignored-directive]
  !WARNING: !DIR$ ALIGN on 'b' is not yet implemented and was ignored [-Werror,-Wignored-directive]
  !WARNING: !DIR$ ALIGN on 'c' is not yet implemented and was ignored [-Werror,-Wignored-directive]
  !WARNING: !DIR$ ALIGN on 'd' is not yet implemented and was ignored [-Werror,-Wignored-directive]
  real :: a(n), b(n), c, d(10), e
  common /cb/ e
end subroutine

! A directive that names something it does not apply to, or that is not in the
! specification part, is not an error either, and its warning belongs to
! -Wignored-directive too.
module m
  !WARNING: !DIR$ ALIGN is ignored for 'k' because it is a named constant [-Werror,-Wignored-directive]
  !dir$ attributes align : 64 :: k
  integer, parameter :: k = 1
  type :: point
    real :: x, y
  end type
  !WARNING: !DIR$ ALIGN is ignored for 'point' because it is not a variable [-Werror,-Wignored-directive]
  !dir$ attributes align : 64 :: point
  real :: shared(4)
contains
  function origin(scale) result(res)
    real :: scale
    !WARNING: !DIR$ ALIGN is ignored for 'scale' because it is a dummy argument [-Werror,-Wignored-directive]
    !WARNING: !DIR$ ALIGN is ignored for 'res' because it is a function result [-Werror,-Wignored-directive]
    !WARNING: !DIR$ ALIGN is ignored for 'shared' because it is not declared in this specification part [-Werror,-Wignored-directive]
    !dir$ attributes align : 64 :: scale, res, shared
    real :: res(2)
    real, allocatable :: work(:)
    res = scale * shared(1:2)
    !WARNING: !DIR$ ALIGN directive is ignored because it is not in the specification part [-Werror,-Wignored-directive]
    !dir$ attributes align : 64 :: work
    allocate(work(2))
  end function
end module

!WARNING: !DIR$ ALIGN directive is ignored because it is not in a program unit [-Werror,-Wignored-directive]
!dir$ attributes align : 64 :: outside
