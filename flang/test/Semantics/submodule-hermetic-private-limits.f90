! RUN: rm -rf %t && split-file --leading-lines %s %t
! RUN: mkdir -p %t/lib %t/client %t/one %t/ord %t/herm %t/fac %t/out
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -module-dir %t/lib %t/lib.f90
! RUN: rm %t/lib/util.mod
! RUN: not %flang_fc1 -fsyntax-only -I %t/lib -module-dir %t/client %t/client_leak.f90 2>&1 | FileCheck %s --check-prefix=LEAK
! RUN: %flang_fc1 -fsyntax-only -pedantic -Werror -I %t/lib -module-dir %t/client %t/client_bind.f90
! RUN: %flang_fc1 -fsyntax-only -module-dir %t/one %t/base.f90
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -module-dir %t/one %t/ext.f90
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t/one %t/same.f90 2>&1 | FileCheck %s --check-prefix=SAME
! RUN: %flang_fc1 -fsyntax-only -module-dir %t/ord %t/twoforms.f90
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -module-dir %t/herm %t/twoforms.f90
! RUN: %flang_fc1 -fsyntax-only -I %t/ord -module-dir %t/fac %t/holder.f90
! RUN: %flang_fc1 -fsyntax-only -I %t/herm -I %t/ord -I %t/fac -module-dir %t/out %t/reader.f90
! RUN: %flang_fc1 -fsyntax-only -I %t/ord -I %t/herm -I %t/fac -module-dir %t/out %t/reader.f90
! In a submodule that is compiled separately from its ancestor module, a
! PRIVATE entity of that ancestor is accessible when it is reached through
! another module file's copy of the ancestor. A copy is recognized by its name,
! so it is accepted nowhere else: not in a module that is compiled from source
! and has the name of a copy, and not in a submodule that is compiled together
! with its ancestor module.

!--- lib.f90
module util
  type handle_t
    integer, private :: secret = 0
  contains
    procedure, private :: p => lib_p
  end type
contains
  subroutine lib_p(self)
    class(handle_t), intent(inout) :: self
  end subroutine
end module

module top_m
  use util, only: handle_t
end module

!--- client_leak.f90
! This module is not the module 'util' that top_m.mod embeds a copy of.
module util
  use top_m, only: handle_t
contains
  subroutine leak(h)
    type(handle_t), intent(inout) :: h
    h%secret = 1
    ! LEAK: client_leak.f90:[[@LINE-1]]:7: error: PRIVATE name 'secret' is accessible only within module 'util'
  end subroutine
end module

!--- client_bind.f90
! The binding 'p' of handle_t is not accessible here, so this 'p' does not
! override it and may have another interface.
module util
  use top_m, only: handle_t
  type, extends(handle_t) :: my_handle_t
  contains
    procedure :: p => my_p
  end type
contains
  subroutine my_p(self, k)
    class(my_handle_t), intent(inout) :: self
    integer, intent(in) :: k
  end subroutine
end module

!--- base.f90
module base_m
  type bt
  contains
    procedure, private :: bp => base_bp
  end type
  interface
    module subroutine run()
    end subroutine
  end interface
contains
  subroutine base_bp(x)
    class(bt), intent(inout) :: x
  end subroutine
end module

!--- ext.f90
module ext_m
  use base_m
  type, extends(bt) :: ext_bt
  end type
end module

!--- same.f90
! base_m is compiled from source here, so the copy of it that ext_m.mod embeds
! is another module, and its PRIVATE binding is not accessible.
include "base.f90"
submodule(base_m) same_s
  use ext_m, only: ext_bt
contains
  module procedure run
    type(ext_bt) :: v
    call v%bp()
    ! SAME: same.f90:[[@LINE-1]]:12: error: PRIVATE name 'bp' is accessible only within module 'base_m'
  end procedure
end submodule

!--- twoforms.f90
module dep
  integer, parameter :: k = kind(1)
end module

module identity
  use dep, only: k
  type holder_t
    integer(k), private :: secret = 0
  end type
  interface
    module integer function readval()
    end function
  end interface
end module

!--- holder.f90
module holder_m
  use identity, only: holder_t
  type(holder_t) :: shared
end module

!--- reader.f90
! The ancestor of this submodule is read from one module file of 'identity',
! and 'shared' gets its type from the other one.
submodule(identity) reader_s
  use holder_m, only: shared
contains
  module procedure readval
    readval = shared%secret
  end procedure
end submodule
