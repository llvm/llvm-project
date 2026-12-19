! RUN: split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/only-input %t/only-input/test.f90 2>&1 | FileCheck --allow-empty --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-real-8 -module-dir %t/only-input %t/only-input/test.f90 2>&1 | FileCheck --allow-empty --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/unused %t/unused/test.f90 2>&1 | FileCheck --allow-empty --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/direct %t/direct/test.f90 2>&1 | FileCheck --check-prefix=TWO --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/nonconstant %t/nonconstant/test.f90 2>&1 | FileCheck --check-prefix=ONE --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/repeated %t/repeated/test.f90 2>&1 | FileCheck --check-prefix=TWO --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/renamed-twice %t/renamed-twice/test.f90 2>&1 | FileCheck --check-prefix=TWO --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/operands %t/operands/test.f90 2>&1 | FileCheck --check-prefix=OPERANDS --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/homonym %t/homonym/test.f90 2>&1 | FileCheck --allow-empty --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: not %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/rejected %t/rejected/test.f90 2>&1 | FileCheck --check-prefix=REJECTED --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/reexport %t/reexport/test.f90 2>&1 | FileCheck --check-prefix=ONE --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -module-dir %t/separate %t/separate/a.f90 2>&1 | FileCheck --allow-empty --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: %flang_fc1 -fsyntax-only -fdefault-integer-8 -I %t/separate -module-dir %t/separate %t/separate/b.f90 2>&1 | FileCheck --check-prefix=ONE --implicit-check-not=NUMERIC_STORAGE_SIZE %s
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t/building %t/building/nss_mod.f90 2>&1 | FileCheck --check-prefix=NOT-BUILDING %s
! RUN: not %flang_fc1 -fsyntax-only -module-dir %t/building %t/building/iso_fortran_env.f90 2>&1 | FileCheck --check-prefix=NOT-BUILDING %s
! RUN: %flang_fc1 -fsyntax-only -fbuilding-intrinsic-modules -module-dir %t/building %t/building/nss_mod.f90
! RUN: FileCheck --check-prefix=MODFILE %s < %t/building/nss_mod.mod

! ONE: warning: NUMERIC_STORAGE_SIZE from ISO_FORTRAN_ENV is not well-defined because compiler options make default INTEGER(KIND=8) and REAL(KIND=4) have different storage sizes (8 and 4 bytes, respectively) [-Wfolding-value-checks]
! ONE: USE-associated here
! TWO-COUNT-2: warning: NUMERIC_STORAGE_SIZE from ISO_FORTRAN_ENV is not well-defined because compiler options make default INTEGER(KIND=8) and REAL(KIND=4) have different storage sizes (8 and 4 bytes, respectively) [-Wfolding-value-checks]
! OPERANDS: test.f90:7:17: warning: NUMERIC_STORAGE_SIZE from ISO_FORTRAN_ENV is not well-defined
! OPERANDS: test.f90:8:19: warning: NUMERIC_STORAGE_SIZE from ISO_FORTRAN_ENV is not well-defined
! REJECTED: error: Reference to 'numeric_storage_size' is ambiguous

! Without -fbuilding-intrinsic-modules, NUMERIC_STORAGE_SIZE cannot be defined
! in any module, including one named ISO_FORTRAN_ENV. With it, its value is
! written unfolded into the module file.
! NOT-BUILDING: error: Value of named constant 'numeric_storage_size' (__builtin_numeric_storage_size()) cannot be computed as a constant value
! MODFILE: integer(4),parameter::numeric_storage_size=__builtin_numeric_storage_size()

!--- only-input/test.f90
subroutine only_input_unit
  use, intrinsic :: iso_fortran_env, only: renamed_input_unit => input_unit
  implicit none
  integer :: i
  i = renamed_input_unit
end subroutine only_input_unit

!--- unused/test.f90
subroutine unused_numeric_storage_size
  use, intrinsic :: iso_fortran_env
  implicit none
  integer :: i
  i = input_unit
end subroutine unused_numeric_storage_size

!--- direct/test.f90
subroutine only_numeric_storage_size
  use, intrinsic :: iso_fortran_env, only: numeric_storage_size
  implicit none
  integer, parameter :: nss = numeric_storage_size
end subroutine only_numeric_storage_size

subroutine renamed_numeric_storage_size
  use, intrinsic :: iso_fortran_env, only: local_nss => numeric_storage_size
  implicit none
  integer, parameter :: nss = local_nss
end subroutine renamed_numeric_storage_size

!--- nonconstant/test.f90
subroutine nonconstant_subexpression(n)
  use, intrinsic :: iso_fortran_env, only: numeric_storage_size
  implicit none
  integer :: n
  n = n + 2 * numeric_storage_size
end subroutine nonconstant_subexpression

!--- repeated/test.f90
subroutine repeated_same_import
  use, intrinsic :: iso_fortran_env, only: numeric_storage_size
  use, intrinsic :: iso_fortran_env, only: numeric_storage_size
  integer, parameter :: nss = numeric_storage_size + numeric_storage_size
end subroutine repeated_same_import

!--- renamed-twice/test.f90
subroutine repeated_renamed_import
  use, intrinsic :: iso_fortran_env, only: first_nss => numeric_storage_size
  use, intrinsic :: iso_fortran_env, only: second_nss => numeric_storage_size
  integer, parameter :: nss = first_nss + second_nss
end subroutine repeated_renamed_import

!--- operands/test.f90
subroutine operands_of_longer_expressions(n, a)
  use, intrinsic :: iso_fortran_env, only: numeric_storage_size
  implicit none
  integer :: n
  ! A specification expression, analyzed during name resolution and visited
  ! again later, and an operand in the middle of a chain of operations.
  real :: a(1 + numeric_storage_size + 1)
  n = n + 1 + 2 + numeric_storage_size + 3 + 4
end subroutine operands_of_longer_expressions

!--- homonym/test.f90
module iso_fortran_env
  integer, parameter :: numeric_storage_size = 123
end module iso_fortran_env

subroutine non_intrinsic_homonym
  use, non_intrinsic :: iso_fortran_env, only: numeric_storage_size
  implicit none
  integer, parameter :: nss = numeric_storage_size
end subroutine non_intrinsic_homonym

!--- rejected/test.f90
module conflicting_nss
  integer, parameter :: numeric_storage_size = 456
end module conflicting_nss

subroutine rejected_intrinsic_import
  use conflicting_nss, only: numeric_storage_size
  use, intrinsic :: iso_fortran_env, only: numeric_storage_size
  ! The ambiguous name is not successfully associated with the intrinsic
  ! constant, so referencing it diagnoses only the import error.
  integer, parameter :: nss = numeric_storage_size
end subroutine rejected_intrinsic_import

!--- reexport/test.f90
module reexported_nss
  use, intrinsic :: iso_fortran_env, only: numeric_storage_size
end module reexported_nss

subroutine import_from_reexport
  use reexported_nss, only: numeric_storage_size
  integer, parameter :: nss = numeric_storage_size
end subroutine import_from_reexport

!--- separate/a.f90
module separate_parent
  use, intrinsic :: iso_fortran_env
  implicit none
  interface
    module subroutine separate_foo
    end subroutine
  end interface
end module

!--- separate/b.f90
submodule (separate_parent) separate_child
contains
  module subroutine separate_foo
    integer, parameter :: nss = numeric_storage_size
  end subroutine
end submodule

!--- building/nss_mod.f90
module nss_mod
  intrinsic :: __builtin_numeric_storage_size
  integer, parameter :: numeric_storage_size = __builtin_numeric_storage_size()
end module

!--- building/iso_fortran_env.f90
module iso_fortran_env
  intrinsic :: __builtin_numeric_storage_size
  integer, parameter :: numeric_storage_size = __builtin_numeric_storage_size()
end module
