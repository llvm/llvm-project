! Check that INDIRECT has a constant logical argument and requires
! DEVICE_TYPE(ANY) only when that argument is true (including when omitted).

! RUN: %python %S/test_errors.py %s %flang_fc1 -fopenmp -fopenmp-version=52

module functions
  implicit none
contains
  function func_host() result(i)
    !ERROR: Only the DEVICE_TYPE(ANY) clause is allowed with the INDIRECT clause on the DECLARE TARGET directive
    !$omp declare target enter(func_host) device_type(host) indirect(.true.)
    character(1) :: i
    i = 'a'
  end function

  function func_nohost() result(i)
    !ERROR: Only the DEVICE_TYPE(ANY) clause is allowed with the INDIRECT clause on the DECLARE TARGET directive
    !$omp declare target enter(func_nohost) device_type(nohost) indirect(.true.)
    character(1) :: i
    i = 'b'
  end function

  ! DEVICE_TYPE(ANY) with INDIRECT is allowed, so no error is expected here.
  function func_any() result(i)
    !$omp declare target enter(func_any) device_type(any) indirect(.true.)
    character(1) :: i
    i = 'c'
  end function

  ! The restriction only applies when INDIRECT evaluates to true, so a
  ! device-only procedure is allowed here.
  function func_false() result(i)
    !$omp declare target enter(func_false) device_type(nohost) indirect(.false.)
    character(1) :: i
    i = 'd'
  end function

  ! The argument may have any logical kind, not just the default one.
  function func_false_kind1() result(i)
    !$omp declare target enter(func_false_kind1) device_type(nohost) indirect(.false._1)
    character(1) :: i
    i = 'e'
  end function

  function func_false_kind8() result(i)
    !$omp declare target enter(func_false_kind8) device_type(nohost) indirect(.false._8)
    character(1) :: i
    i = 'f'
  end function

  subroutine nonconstant(flag)
    logical :: flag
    !ERROR: The argument of the INDIRECT clause must be a constant scalar logical expression
    !$omp declare target enter(nonconstant) indirect(flag)
  end subroutine

  subroutine nonconstant_nohost(flag)
    logical(8) :: flag
    !ERROR: The argument of the INDIRECT clause must be a constant scalar logical expression
    !$omp declare target enter(nonconstant_nohost) indirect(flag) device_type(nohost)
  end subroutine

  subroutine nonconstant_expr(flag)
    logical :: flag
    !ERROR: The argument of the INDIRECT clause must be a constant scalar logical expression
    !$omp declare target enter(nonconstant_expr) indirect(flag .and. .false.) device_type(nohost)
  end subroutine

  subroutine constant_expr()
    logical(8), parameter :: disabled = .false._8
    !$omp declare target enter(constant_expr) indirect(.not. disabled)
  end subroutine

  subroutine constant_false_nohost()
    logical(1), parameter :: disabled = .false._1
    !$omp declare target enter(constant_false_nohost) indirect(disabled) device_type(nohost)
  end subroutine

  subroutine implicit_true_nohost()
    !ERROR: Only the DEVICE_TYPE(ANY) clause is allowed with the INDIRECT clause on the DECLARE TARGET directive
    !$omp declare target enter(implicit_true_nohost) indirect device_type(nohost)
  end subroutine
end module
