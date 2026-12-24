! RUN: split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -module-dir %t %t/m.f90
! RUN: %flang_fc1 -fsyntax-only -module-dir %t %t/client.f90
! The module file must be written for a module whose binding target has the
! name of a specific intrinsic function, so that a client can use the type.

!--- m.f90
module bindings11m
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

!--- client.f90
module bindings11c
  use bindings11m, only: t
  implicit none
contains
  integer function get_position(obj) result(res)
    class(t), intent(in) :: obj
    res = obj%index()
  end function
end module
