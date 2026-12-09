! RUN: %python %S/test_errors.py %s %flang_fc1
! An intrinsic procedure declared with an INTRINSIC statement in a module and
! then referenced there must remain use-associated, so that it can be passed
! as an actual argument in a scope that uses the module.
module m
  implicit none
  intrinsic abs
contains
  subroutine check()
    if (abs(-1) /= 1) stop 1
  end subroutine
end module

module m2
  implicit none
  real, intrinsic :: sin
contains
  subroutine check()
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
