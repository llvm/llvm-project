! RUN: %python %S/test_errors.py %s %flang_fc1
! A bare NULL() actual argument is compatible with an OPTIONAL dummy data
! object in generic resolution (it is treated as an absent argument).
module m
  use, intrinsic :: iso_c_binding
  implicit none
  interface mk
    function mk_c(n, inembed, onembed) bind(c, name="mk_c")
      import :: c_int
      integer(c_int), value :: n
      integer(c_int), optional :: inembed(*), onembed(*)
      integer(c_int) :: mk_c
    end function
  end interface
  interface req
    function req_c(n, a) bind(c, name="req_c")
      import :: c_int
      integer(c_int), value :: n
      integer(c_int) :: a(*)
      integer(c_int) :: req_c
    end function
  end interface
  interface sopt
    function sopt_c(n, x) bind(c, name="sopt_c")
      import :: c_int
      integer(c_int), value :: n
      integer(c_int), optional :: x
      integer(c_int) :: sopt_c
    end function
  end interface
  interface sreq
    function sreq_c(n, x) bind(c, name="sreq_c")
      import :: c_int
      integer(c_int), value :: n
      integer(c_int) :: x
      integer(c_int) :: sreq_c
    end function
  end interface
  interface arank
    subroutine arank_s(x)
      real, optional :: x(..)
    end subroutine
  end interface
  interface arank_req
    subroutine arank_req_s(x)
      real :: x(..)
    end subroutine
  end interface
  interface amb
    subroutine amb_i(x)
      integer, optional :: x(*)
    end subroutine
    subroutine amb_r(x)
      real, optional :: x(*)
    end subroutine
  end interface
end module
program p
  use m
  implicit none
  integer(c_int) :: r
  r = mk(1_c_int, null(), null())
  r = mk(1_c_int, null())
  !ERROR: No specific function of generic 'req' matches the actual arguments
  r = req(1_c_int, null())
  r = sopt(1_c_int, null())
  !ERROR: No specific function of generic 'sreq' matches the actual arguments
  r = sreq(1_c_int, null())
  ! F2023 16.9.155 p6 asks for MOLD= when NULL() is associated with an
  ! assumed-rank dummy, but a bare NULL() is accepted for an OPTIONAL one: it
  ! means the argument is absent, so its rank is not meaningful. Direct
  ! references already accept this (call39.f90), as do gfortran and ifx, so
  ! generic references accept it too. A non-optional assumed-rank dummy still
  ! requires MOLD=.
  call arank(null())
  !ERROR: No specific subroutine of generic 'arank_req' matches the actual arguments
  call arank_req(null())
  !ERROR: The actual arguments to the generic procedure 'amb' matched multiple specific procedures, perhaps due to use of NULL() without MOLD= or an actual procedure with an implicit interface
  call amb(null())
end program
