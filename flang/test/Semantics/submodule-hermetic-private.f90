! RUN: rm -rf %t && split-file --leading-lines %s %t
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -module-dir %t %t/base.f90
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -module-dir %t %t/ext.f90
! RUN: %flang_fc1 -fsyntax-only -pedantic -Werror -module-dir %t %t/impl.f90
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t %t/bad.f90 2>&1 | FileCheck %s
! A hermetic module file embeds a copy of each module that it depends on. In
! a submodule, a PRIVATE entity of its ancestor module is accessible when it
! is reached through such a copy, as it is when reached directly. A PRIVATE
! entity of another module is not.

!--- base.f90
module other_m
  type ot
    integer, private :: hidden = 0
  end type
end module

module base_m
  type pt
    private
    integer :: secret = 1
  end type
  type, abstract :: at
  contains
    procedure(iface), deferred, private :: p
  end type
  abstract interface
    subroutine iface(x)
      import at
      class(at), intent(inout) :: x
    end subroutine
  end interface
  interface
    module subroutine s(x)
      type(pt), intent(inout) :: x
    end subroutine
  end interface
end module

!--- ext.f90
module ext_m
  use other_m
  use base_m
  type, extends(pt) :: ext_pt
    integer :: more = 0
  end type
  type, abstract, extends(at) :: ext_at
  end type
  type(pt) :: shared_pt
  type(ot) :: shared_ot
end module

!--- impl.f90
submodule(base_m) impl_s
  use ext_m, only: ext_pt, ext_at, shared_pt
  type, extends(ext_at) :: leaf
  contains
    procedure :: p => leaf_p
  end type
contains
  subroutine leaf_p(x)
    class(leaf), intent(inout) :: x
  end subroutine
  module procedure s
    type(ext_pt) :: e
    e%secret = x%secret
    shared_pt%secret = e%secret
    x = shared_pt
  end procedure
end submodule

!--- bad.f90
submodule(base_m) bad_s
  use ext_m, only: shared_ot
contains
  module procedure s
    shared_ot%hidden = 1
    ! CHECK: bad.f90:[[@LINE-1]]:15: error: PRIVATE name 'hidden' is accessible only within module 'other_m'
  end procedure
end submodule
