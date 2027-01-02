! RUN: %flang_fc1 -fopenmp -fopenmp-version=52 -fdebug-dump-symbols %s 2>&1 | FileCheck %s

! A local DECLARE REDUCTION merges with the DECLARE REDUCTION with the
! same name from the module.
! Note: technically speaking, the spec requires that if the reduction-
! identifier is a user-defined operator, the interface for the operator
! must be accessible where the DECLARE REDUCTION directive is present.
! It does not say that the types in the reduction must be valid for the
! operator, although it's not clear whether that's intentional or not.
! Here, the .shared. operator is only valid for t_real, but the
! reduction is defined for t_real and t_int.

!CHECK: Module scope: m_real_shadow
!CHECK: op.shared., PUBLIC: UserReductionDetails TYPE(t_real)
!CHECK: MainProgram scope
!CHECK: op.shared.: UserReductionDetails TYPE(t_int) TYPE(t_real)

module m_real_shadow
  type :: t_real
    real :: val = 0.0
  end type
  interface operator(.shared.)
    module procedure add_real
  end interface
  !$omp declare reduction(.shared.:t_real:omp_out%val=omp_out%val+omp_in%val) &
  !$omp   initializer(omp_priv=t_real(0.0))
contains
  type(t_real) function add_real(a, b)
    type(t_real), intent(in) :: a, b
    add_real%val = a%val + b%val
  end function
end module

program test_shadowed_reduction
  use m_real_shadow   ! imports operator(.shared.) and the t_real reduction
  type :: t_int
    integer :: val = 0
  end type
  type(t_real) :: y
  integer :: i
  ! Local declaration merges with the module reduction.
  !$omp declare reduction(.shared.:t_int:omp_out%val=omp_out%val+omp_in%val) &
  !$omp   initializer(omp_priv=t_int(0))
  y = t_real(0.0)
  !$omp parallel do reduction(.shared.:y)
  do i = 1, 10
    y%val = y%val + 1.0
  end do
  !$omp end parallel do
end program
