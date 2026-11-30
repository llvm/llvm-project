! RUN: rm -rf %t && split-file --leading-lines %s %t
! RUN: %flang_fc1 -fsyntax-only -module-dir %t %t/parent.f90
! RUN: %flang_fc1 -fsyntax-only -Wunused-variable -module-dir %t %t/warn.f90 2>&1 | FileCheck %s --check-prefix=WARN
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t %t/error.f90 2>&1 | FileCheck %s --check-prefix=ERROR
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t %t/use.f90 2>&1 | FileCheck %s --check-prefix=USE
! RUN: %flang_fc1 -fsyntax-only -Werror -module-dir %t %t/leaf.f90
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
  ! A warning from name resolution.
  !dir$ align(64) :: c1
  ! WARN: warn.f90:[[@LINE-1]]:22: warning: !DIR$ ALIGN is ignored for 'c1' because it is in COMMON or EQUIVALENCE storage
  real :: c1
  common /blk/ c1
  ! A warning from the declaration checks.
  type seq_t
    ! WARN: warn.f90:[[@LINE-1]]:3: warning: A sequence type should have at least one component
    sequence
  end type
contains
  module procedure sub
    ! A warning from the pass over the scopes.
    real :: unused
    ! WARN: warn.f90:[[@LINE-1]]:13: warning: Value of local variable 'unused' is never used
  end procedure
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
! The module file of a submodule is still a module file: the empty sequence
! type of warn_s gets no warning where its module file is read.
submodule(parent_m:warn_s) leaf_s
end submodule
