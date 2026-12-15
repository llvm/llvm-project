! RUN: %python %S/test_errors.py %s %flang_fc1
! An intrinsic procedure declared with an INTRINSIC statement in a module and
! then referenced there must remain use-associated, so that it can be passed
! as an actual argument in a scope that uses the module.
module m
  implicit none
  intrinsic abs
contains
  subroutine check_m()
    if (abs(-1) /= 1) stop 1
  end subroutine
end module

module m2
  implicit none
  real, intrinsic :: sin
contains
  subroutine check_m2()
    if (sin(0.) /= 0.) stop 1
  end subroutine
end module

program p
  use m
  use m2
  implicit none
  call take(abs)
  call take(sin)
contains
  subroutine take(f)
    interface
      function f(r)
        real, intent(in) :: r
      end function
    end interface
    print *, f(-2.0)
  end subroutine
end program

! A reference to an explicitly INTRINSIC name must keep the attribute explicit
! for a later duplicate check, a later program unit, and generic resolution.
module dup
  intrinsic abs
  integer, parameter :: n = abs(-1)
  !ERROR: INTRINSIC attribute was already specified on 'abs'
  intrinsic abs
end module

module noref
  intrinsic abs
end module
subroutine first()
  use noref
  if (abs(-1) /= 1) stop 1
end subroutine
subroutine second()
  use noref
  implicit none
  call take(abs)
end subroutine

module lib
  intrinsic max
  integer, parameter :: n = max(1,2)
end module
subroutine host
  interface max
    integer function other(i,j)
    end function
  end interface
contains
  subroutine test()
    use lib
    ! If the host's specific were chosen, k would not be a constant.
    integer, parameter :: k = max(1,2)
  end subroutine
end subroutine
