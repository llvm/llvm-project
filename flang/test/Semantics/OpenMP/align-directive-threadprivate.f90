! RUN: %python %S/../test_errors.py %s %flang_fc1 %openmp_flags -Werror
! RUN: %flang_fc1 -fsyntax-only %openmp_flags -Werror -Wno-ignored-directive %s
! RUN: %flang_fc1 -fsyntax-only %openmp_flags -w %s
! The OpenMP runtime allocates the copies of a THREADPRIVATE variable that
! the threads get, without the alignment of a !DIR$ ALIGN directive. The
! directive still aligns the variable itself.

module align_threadprivate
  ! The two directives can come in either order.
  !dir$ align(64) :: before
  real :: before(100)
  !WARNING: !DIR$ ALIGN is ignored for the THREADPRIVATE copies of 'before' [-Wignored-directive]
  !$omp threadprivate(before)

  real :: after(100)
  !WARNING: !DIR$ ALIGN is ignored for the THREADPRIVATE copies of 'after' [-Wignored-directive]
  !$omp threadprivate(after)
  !dir$ align(64) :: after

  ! A variable gets one warning.
  !dir$ align(64) :: twice
  real :: twice(100)
  !WARNING: !DIR$ ALIGN is ignored for the THREADPRIVATE copies of 'twice' [-Wignored-directive]
  !$omp threadprivate(twice)
  !$omp threadprivate(twice)

  ! No !DIR$ ALIGN directive: no warning.
  real :: plain(100)
  !$omp threadprivate(plain)

  ! Not THREADPRIVATE: no warning.
  !dir$ align(64) :: shared
  real :: shared(100)
end module

subroutine local()
  !dir$ align(128) :: x
  real, save :: x(10), y(10)
  !WARNING: !DIR$ ALIGN is ignored for the THREADPRIVATE copies of 'x' [-Wignored-directive]
  !$omp threadprivate(x, y)
  !dir$ align(32) :: z
  real, save :: z
  !WARNING: !DIR$ ALIGN is ignored for the THREADPRIVATE copies of 'z' [-Wignored-directive]
  !$omp threadprivate(z)
end subroutine

! A variable in COMMON has no alignment: the directive was ignored already.
subroutine common_block()
  real :: c(10)
  common /blk/ c
  !WARNING: !DIR$ ALIGN is ignored for 'c' because it is in COMMON or EQUIVALENCE storage [-Wignored-directive]
  !dir$ align(64) :: c
  !$omp threadprivate(/blk/)
end subroutine

! Using the module does not repeat the warning.
subroutine user()
  use align_threadprivate
  before = 1.0
end subroutine
