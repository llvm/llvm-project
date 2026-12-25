! The storage that a declarative OpenMP ALLOCATE directive allocates for a
! variable replaces the storage that a !DIR$ ALIGN directive aligned, so the
! directive has no effect. Lowering warns about it through the ordinary
! diagnostics, unless the ALIGN clause of the ALLOCATE directive asks for at
! least the same alignment.

! RUN: %flang_fc1 %openmp_flags -fopenmp-version=51 -emit-hlfir -o /dev/null %s 2>&1 | FileCheck %s --implicit-check-not="DIR$ ALIGN is ignored"
! RUN: %flang_fc1 %openmp_flags -fopenmp-version=51 -emit-hlfir -o /dev/null -Wno-ignored-directive %s 2>&1 | FileCheck %s --allow-empty --check-prefix=QUIET
! RUN: not %flang_fc1 %openmp_flags -fopenmp-version=51 -emit-hlfir -o /dev/null -Werror -Wno-experimental-option %s 2>&1 | FileCheck %s --implicit-check-not="DIR$ ALIGN is ignored"

! QUIET-NOT: DIR$ ALIGN is ignored

subroutine test_allocate()
  !dir$ align(128) :: a
  real :: a(100)
  !$omp allocate(a)
  ! CHECK: align-directive-allocate.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for 'a' because the OpenMP ALLOCATE directive allocates it; use its ALIGN clause [-Wignored-directive]
  a = 1.0
end subroutine

! The directives can come in either order.
subroutine test_allocate_first()
  real :: b(100)
  !$omp allocate(b) allocator(1)
  ! CHECK: align-directive-allocate.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for 'b' because the OpenMP ALLOCATE directive allocates it; use its ALIGN clause [-Wignored-directive]
  !dir$ align(128) :: b
  b = 1.0
end subroutine

! A smaller ALIGN clause does not satisfy the request.
subroutine test_smaller_align_clause()
  !dir$ align(128) :: c
  real :: c(100)
  !$omp allocate(c) align(64)
  ! CHECK: align-directive-allocate.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for 'c' because the OpenMP ALLOCATE directive allocates it; use its ALIGN clause [-Wignored-directive]
  c = 1.0
end subroutine

! One warning for each aligned variable of the list.
subroutine test_list()
  !dir$ align(64) :: d, f
  real :: d(100), e(100), f(100)
  !$omp allocate(d, e, f)
  ! CHECK: align-directive-allocate.f90:[[@LINE-1]]:9: warning: !DIR$ ALIGN is ignored for 'd' because the OpenMP ALLOCATE directive allocates it; use its ALIGN clause [-Wignored-directive]
  ! CHECK: align-directive-allocate.f90:[[@LINE-2]]:9: warning: !DIR$ ALIGN is ignored for 'f' because the OpenMP ALLOCATE directive allocates it; use its ALIGN clause [-Wignored-directive]
  d = 1.0
  e = 2.0
  f = 3.0
end subroutine

! An ALIGN clause that asks for at least the alignment of the directive.
subroutine test_sufficient_align_clause()
  !dir$ align(128) :: g, h
  real :: g(100), h(100)
  !$omp allocate(g) align(128)
  !$omp allocate(h) align(256)
  g = 1.0
  h = 2.0
end subroutine

! Without a !DIR$ ALIGN directive.
subroutine test_no_directive()
  real :: p(100)
  !$omp allocate(p)
  p = 1.0
end subroutine

! The ALLOCATE directive is not applied to a SAVE variable yet: the variable
! keeps its own storage, and that storage is aligned.
subroutine test_save()
  !dir$ align(128) :: s
  real, save :: s(100)
  !$omp allocate(s) allocator(1)
  s = 1.0
end subroutine
