! RUN: not %flang_fc1 -fsyntax-only -pedantic %s 2>&1 | FileCheck %s
! A message about an object that !DIR$ IGNORE_TKR should not or may not apply
! to is reported at the declaration of the object, with the location of the
! directive attached.

module m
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
  end interface
contains
  subroutine no_names(x)
    !dir$ ignore_tkr
    real, allocatable :: x
  end
end module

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

! A directive without names applies to every dummy argument.
! CHECK: ignore_tkr06.f90:21:26: error: !DIR$ IGNORE_TKR may not apply to an allocatable or pointer
! CHECK-NEXT: real, allocatable :: x
! CHECK-NEXT: ^
! CHECK-NEXT: ignore_tkr06.f90:20:11: !DIR$ IGNORE_TKR directive
! CHECK-NEXT: !dir$ ignore_tkr
! CHECK-NEXT: ^

! The directive is the only declaration of the name: the error is already at
! the directive.
! CHECK: ignore_tkr06.f90:26:20: error: !DIR$ IGNORE_TKR directive may apply only to a dummy data argument
! CHECK-NEXT: !dir$ ignore_tkr y
! CHECK-NEXT: ^
! CHECK-NOT: {{[0-9]}}: !DIR$ IGNORE_TKR directive
