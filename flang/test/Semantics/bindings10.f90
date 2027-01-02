! RUN: %python %S/test_errors.py %s %flang_fc1
! A type-bound procedure binding may name a module procedure (here a separate
! module procedure interface declared after the type) whose name is also that
! of a specific intrinsic function.
module m1
  implicit none
  private
  public :: t
  type :: t
  contains
    procedure :: index => index
  end type
  interface
    module integer function index(this) result(res)
      class(t), intent(in) :: this
    end function
  end interface
end module

module m2
  type :: t
  contains
    procedure :: index => index
  end type
contains
  integer function index(this)
    class(t), intent(in) :: this
    index = 1
  end function
end module

module m3
  type :: t
  contains
    !ERROR: 'cos' must be either an accessible module procedure or an external procedure with an explicit interface
    procedure :: cos => cos
  end type
end module

module m4
  implicit none
  type :: t
  contains
    procedure :: index ! no "=>"
    procedure, nopass :: amax1 ! restricted specific intrinsic name
  end type
  interface
    module integer function index(this)
      class(t), intent(in) :: this
    end function
    module real function amax1(x)
      real, intent(in) :: x
    end function
  end interface
end module

subroutine s5
  type :: t
  contains
    procedure, nopass :: index
  end type
  interface
    integer function index()
    end function
  end interface
end subroutine
