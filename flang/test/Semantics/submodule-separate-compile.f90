! RUN: rm -rf %t && split-file --leading-lines %s %t
! RUN: %flang_fc1 -fsyntax-only -module-dir %t %t/parent.f90
! RUN: %flang_fc1 -fsyntax-only -pedantic -module-dir %t %t/warn.f90 2>&1 | FileCheck %s --check-prefix=WARN
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t %t/error.f90 2>&1 | FileCheck %s --check-prefix=ERROR
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t %t/use.f90 2>&1 | FileCheck %s --check-prefix=USE
! RUN: %flang_fc1 -fsyntax-only -pedantic -Werror -module-dir %t %t/leaf.f90
! RUN: %flang_fc1 -fsyntax-only -Wunused-variable -module-dir %t %t/nested.f90 2>&1 | FileCheck %s --check-prefix=NESTED
! A submodule that is compiled separately from its ancestor module gets the
! same diagnostics as one that is compiled together with it. The scope of the
! ancestor is read from a module file, but the submodule is not a module file.

!--- parent.f90
module other_m
  type t
    integer, private :: hidden = 0
  end type
  integer, private :: priv_var = 0
end module

module parent_m
  interface
    module subroutine sub(x)
      real :: x
    end subroutine
  end interface
end module

!--- warn.f90
submodule(parent_m) warn_s
  ! Warnings from name resolution.
  !dir$ align(64) :: c1
  ! WARN: warn.f90:[[@LINE-1]]:22: warning: !DIR$ ALIGN is ignored for 'c1' because it is in COMMON or EQUIVALENCE storage
  real :: c1
  common /blk/ c1
  type seq_t
    ! WARN: warn.f90:[[@LINE-1]]:3: warning: A sequence type should have at least one component
    sequence
  end type
  ! A warning from the declaration checks.
  integer :: warn_s
  ! WARN: warn.f90:[[@LINE-1]]:14: portability: Name 'warn_s' declared in a submodule should not have the same name as the submodule
contains
  module procedure sub
    ! Warnings from the passes over the scopes.
    real :: unused
    ! WARN: warn.f90:[[@LINE-1]]:13: warning: Value of local variable 'unused' is never used
  end procedure
  function undefined()
    ! WARN: warn.f90:[[@LINE-1]]:12: warning: Function result is never defined
  end function
end submodule

!--- error.f90
submodule(parent_m) error_s
  use other_m
contains
  module procedure sub
    type(t) :: obj
    obj%hidden = 1
    ! ERROR: error.f90:[[@LINE-1]]:9: error: PRIVATE name 'hidden' is accessible only within module 'other_m'
  end procedure
end submodule

!--- use.f90
submodule(parent_m) use_s
  use other_m, only: priv_var
  ! USE: use.f90:[[@LINE-1]]:22: error: 'priv_var' is PRIVATE in 'other_m'
end submodule

!--- leaf.f90
! The module file of a submodule is still a module file: what warn_s got
! warnings for gets none where its module file is read.
submodule(parent_m:warn_s) leaf_s
end submodule

!--- nested.f90
! The parent of this submodule is a submodule that is read from a module
! file.
submodule(parent_m:warn_s) nested_s
contains
  subroutine local()
    real :: unused_nested
    ! NESTED: nested.f90:[[@LINE-1]]:13: warning: Value of local variable 'unused_nested' is never used
  end subroutine
  function undefined_nested()
    ! NESTED: nested.f90:[[@LINE-1]]:12: warning: Function result is never defined
  end function
end submodule
