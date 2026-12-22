! RUN: %python %S/../test_errors.py %s %flang_fc1 -fopenmp -fopenmp-version=60 -fopenmp-is-target-device
! RUN: %flang_fc1 -fopenmp -fopenmp-version=60 -fsyntax-only %s
!
! A procedure that accesses a THREADPRIVATE variable and is called from an
! explicitly DECLARE TARGET procedure is implicitly DECLARE TARGET. The access
! is diagnosed when compiling for the target device only.

subroutine s
  integer, save :: t
  !$omp threadprivate(t)
  !ERROR: A THREADPRIVATE variable 't' cannot be accessed in procedure 's', which is implicitly DECLARE TARGET
  t = 0
end

subroutine f
  !$omp declare_target
  call s()
end
