! RUN: %flang_fc1 -fdebug-unparse-with-symbols %s | FileCheck %s

! A compiler directive that names an object. Outside of a derived type
! definition the directive is not a statement, and this used to crash.
! No symbol is printed at such a directive.

subroutine align_directive()
  real :: a(16)
  !dir$ align(64) :: a
  ! This directive precedes the declaration of b, so b is defined at its
  ! declaration.
  !dir$ align(64) :: b
  real :: b(16)
  real :: c(8), d(8)
  !dir$ align(32) :: c, d
  a = 0.
end
! CHECK: !DEF: /align_directive (Subroutine) Subprogram
! CHECK-NEXT: subroutine align_directive
! CHECK-NEXT: !DEF: /align_directive/a ObjectEntity REAL(4)
! CHECK-NEXT: real a(16)
! CHECK-NEXT: !dir$ align(64) :: a
! CHECK-NEXT: !dir$ align(64) :: b
! CHECK-NEXT: !DEF: /align_directive/b ObjectEntity REAL(4)
! CHECK-NEXT: real b(16)
! CHECK-NEXT: !DEF: /align_directive/c ObjectEntity REAL(4)
! CHECK-NEXT: !DEF: /align_directive/d ObjectEntity REAL(4)
! CHECK-NEXT: real c(8), d(8)
! CHECK-NEXT: !dir$ align(32) :: c, d
! CHECK-NEXT: !REF: /align_directive/a
! CHECK-NEXT: a = 0.
! CHECK-NEXT: end subroutine

module m
  interface
    subroutine ignore_tkr_directive(x)
      !dir$ ignore_tkr x
      real :: x(16)
    end subroutine
  end interface
! CHECK: !DEF: /m/ignore_tkr_directive EXTERNAL, PUBLIC (Subroutine) Subprogram
! CHECK-NEXT: !DEF: /m/ignore_tkr_directive/x ObjectEntity REAL(4)
! CHECK-NEXT: subroutine ignore_tkr_directive (x)
! CHECK-NEXT: !dir$ ignore_tkr x
! CHECK-NEXT: !REF: /m/ignore_tkr_directive/x
! CHECK-NEXT: real x(16)
! CHECK-NEXT: end subroutine

  ! Among the components of a derived type the directive is a statement.
  type t
    !dir$ align(32) :: c
    real :: c(8)
  end type
! CHECK: !DEF: /m/t PUBLIC DerivedType
! CHECK-NEXT: type :: t
! CHECK-NEXT: !DEF: /m/t/c ObjectEntity REAL(4)
! CHECK-NEXT: !dir$ align(32) :: c
! CHECK-NEXT: !REF: /m/t/c
! CHECK-NEXT: real :: c(8)
! CHECK-NEXT: end type

  real :: v(8), w(8)
contains
  ! No statement of this subroutine names v, so v is not listed in it.
  subroutine only_in_directive()
    !dir$ prefetch v
    w = 0.
  end subroutine
! CHECK: !DEF: /m/only_in_directive PUBLIC (Subroutine) Subprogram
! CHECK-NEXT: subroutine only_in_directive
! CHECK-NEXT: !dir$ prefetch v
! CHECK-NEXT: !REF: /m/w
! CHECK-NEXT: w = 0.
! CHECK-NEXT: end subroutine
end module

subroutine assume_aligned_directive(x)
  real :: x(16)
  !dir$ assume_aligned x:64
  x = 0.
end
! CHECK: subroutine assume_aligned_directive (x)
! CHECK-NEXT: !REF: /assume_aligned_directive/x
! CHECK-NEXT: real x(16)
! CHECK-NEXT: !dir$ assume_aligned x:64
! CHECK-NEXT: !REF: /assume_aligned_directive/x
! CHECK-NEXT: x = 0.
! CHECK-NEXT: end subroutine

subroutine prefetch_directive(x, n)
  integer :: n, i
  real :: x(n)
  !dir$ prefetch x
  do i = 1, n - 1
    !dir$ prefetch x(i+1)
    x(i) = 0.
  end do
end
! CHECK: subroutine prefetch_directive (x, n)
! CHECK: real x(n)
! CHECK-NEXT: !dir$ prefetch x
! CHECK-NEXT: !REF: /prefetch_directive/i
! CHECK-NEXT: !REF: /prefetch_directive/n
! CHECK-NEXT: do i=1,n-1
! CHECK-NEXT: !dir$ prefetch x(i+1)
! CHECK-NEXT: !REF: /prefetch_directive/x
! CHECK-NEXT: !REF: /prefetch_directive/i
! CHECK-NEXT: x(i) = 0.
! CHECK-NEXT: end do
! CHECK-NEXT: end subroutine
