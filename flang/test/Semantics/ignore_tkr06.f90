! RUN: not %flang_fc1 -fsyntax-only -pedantic %s 2>&1 | FileCheck %s
! A message about an object that !DIR$ IGNORE_TKR should not or may not apply
! to is reported at the declaration of the object, with the location of the
! directive attached.

module ignore_tkr06_m
  interface
    subroutine named(x)
      real :: x(:)
      !dir$ ignore_tkr(r) x
      ! CHECK: ignore_tkr06.f90:[[@LINE-2]]:15: warning: !DIR$ IGNORE_TKR(R) should not apply to a dummy argument passed via descriptor
      ! CHECK-NEXT: real :: x(:)
      ! CHECK-NEXT: ^
      ! CHECK-NEXT: ignore_tkr06.f90:[[@LINE-4]]:27: !DIR$ IGNORE_TKR directive
      ! CHECK-NEXT: !dir$ ignore_tkr(r) x
      ! CHECK-NEXT: ^
    end
    subroutine replaced(x)
      !dir$ ignore_tkr(t) x
      real :: x(:)
      !dir$ ignore_tkr(r) x
      ! The later directive replaces the earlier one.
      ! CHECK: ignore_tkr06.f90:[[@LINE-3]]:15: warning: !DIR$ IGNORE_TKR(R) should not apply to a dummy argument passed via descriptor
      ! CHECK-NEXT: real :: x(:)
      ! CHECK-NEXT: ^
      ! CHECK-NEXT: ignore_tkr06.f90:[[@LINE-5]]:27: !DIR$ IGNORE_TKR directive
      ! CHECK-NEXT: !dir$ ignore_tkr(r) x
      ! CHECK-NEXT: ^
    end
    module subroutine separate(x)
      !dir$ ignore_tkr(r) x
      real :: x(..)
      ! CHECK: ignore_tkr06.f90:[[@LINE-1]]:15: warning: !DIR$ IGNORE_TKR(R) is not meaningful for an assumed-rank array
      ! CHECK-NEXT: real :: x(..)
      ! CHECK-NEXT: ^
      ! CHECK-NEXT: ignore_tkr06.f90:[[@LINE-5]]:27: !DIR$ IGNORE_TKR directive
      ! CHECK-NEXT: !dir$ ignore_tkr(r) x
      ! CHECK-NEXT: ^
      ! The dummy argument of the separate module procedure defined in the
      ! submodule is a copy of this one. The message is not repeated for the
      ! copy.
      ! CHECK-NOT: is not meaningful for an assumed-rank array
    end
  end interface
contains
  subroutine no_names(x)
    ! A directive without names applies to every dummy argument.
    !dir$ ignore_tkr
    real, allocatable :: x
    ! CHECK: ignore_tkr06.f90:[[@LINE-1]]:26: error: !DIR$ IGNORE_TKR may not apply to an allocatable or pointer
    ! CHECK-NEXT: real, allocatable :: x
    ! CHECK-NEXT: ^
    ! CHECK-NEXT: ignore_tkr06.f90:[[@LINE-5]]:11: !DIR$ IGNORE_TKR directive
    ! CHECK-NEXT: !dir$ ignore_tkr
    ! CHECK-NEXT: ^
  end
end module

submodule(ignore_tkr06_m) sm
contains
  module procedure separate
  end
end

subroutine no_declaration
  ! The directive is the only declaration of the name: the error is already
  ! at the directive.
  !dir$ ignore_tkr y
  ! CHECK: ignore_tkr06.f90:[[@LINE-1]]:20: error: !DIR$ IGNORE_TKR directive may apply only to a dummy data argument
  ! CHECK-NEXT: !dir$ ignore_tkr y
  ! CHECK-NEXT: ^
  ! CHECK-NOT: {{[0-9]}}: !DIR$ IGNORE_TKR directive
end
