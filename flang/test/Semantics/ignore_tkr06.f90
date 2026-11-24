! RUN: not %flang_fc1 -fsyntax-only -pedantic %s 2>&1 | FileCheck %s
! A message about an object that !DIR$ IGNORE_TKR should not or may not apply
! to is reported at the declaration of the object, with the location of the
! directive attached.

module ignore_tkr06_m
  interface
    subroutine named(x)
      real :: x(:)
      !dir$ ignore_tkr(r) x
    end
    subroutine replaced(x)
      !dir$ ignore_tkr(t) x
      real :: x(:)
      !dir$ ignore_tkr(r) x
    end
    module subroutine separate(x)
      !dir$ ignore_tkr(r) x
      real :: x(..)
    end
  end interface
contains
  subroutine no_names(x)
    !dir$ ignore_tkr
    real, allocatable :: x
  end
end module

submodule(ignore_tkr06_m) sm
contains
  module procedure separate
  end
end

subroutine no_declaration
  !dir$ ignore_tkr y
end

! CHECK: ignore_tkr06.f90:9:15: warning: !DIR$ IGNORE_TKR(R) should not apply to a dummy argument passed via descriptor
! CHECK-NEXT: real :: x(:)
! CHECK-NEXT: ^
! CHECK-NEXT: ignore_tkr06.f90:10:27: !DIR$ IGNORE_TKR directive
! CHECK-NEXT: !dir$ ignore_tkr(r) x
! CHECK-NEXT: ^

! The later directive replaces the earlier one.
! CHECK: ignore_tkr06.f90:14:15: warning: !DIR$ IGNORE_TKR(R) should not apply to a dummy argument passed via descriptor
! CHECK-NEXT: real :: x(:)
! CHECK-NEXT: ^
! CHECK-NEXT: ignore_tkr06.f90:15:27: !DIR$ IGNORE_TKR directive
! CHECK-NEXT: !dir$ ignore_tkr(r) x
! CHECK-NEXT: ^

! The dummy argument of the separate module procedure is a copy of the one in
! the interface. The message is not repeated for the copy.
! CHECK: ignore_tkr06.f90:19:15: warning: !DIR$ IGNORE_TKR(R) is not meaningful for an assumed-rank array
! CHECK-NEXT: real :: x(..)
! CHECK-NEXT: ^
! CHECK-NEXT: ignore_tkr06.f90:18:27: !DIR$ IGNORE_TKR directive
! CHECK-NEXT: !dir$ ignore_tkr(r) x
! CHECK-NEXT: ^
! CHECK-NOT: is not meaningful for an assumed-rank array

! A directive without names applies to every dummy argument.
! CHECK: ignore_tkr06.f90:25:26: error: !DIR$ IGNORE_TKR may not apply to an allocatable or pointer
! CHECK-NEXT: real, allocatable :: x
! CHECK-NEXT: ^
! CHECK-NEXT: ignore_tkr06.f90:24:11: !DIR$ IGNORE_TKR directive
! CHECK-NEXT: !dir$ ignore_tkr
! CHECK-NEXT: ^

! The directive is the only declaration of the name: the error is already at
! the directive.
! CHECK: ignore_tkr06.f90:36:20: error: !DIR$ IGNORE_TKR directive may apply only to a dummy data argument
! CHECK-NEXT: !dir$ ignore_tkr y
! CHECK-NEXT: ^
! CHECK-NOT: {{[0-9]}}: !DIR$ IGNORE_TKR directive
