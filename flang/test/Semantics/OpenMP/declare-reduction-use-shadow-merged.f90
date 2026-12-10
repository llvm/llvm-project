! RUN: %flang_fc1 -fopenmp -fopenmp-version=52 -fdebug-dump-symbols %s 2>&1 | FileCheck %s

!CHECK: Module scope: m_int
!CHECK: op.shared., PUBLIC: UserReductionDetails TYPE(t_int)
!CHECK: t_int, PUBLIC: DerivedType components: val
!CHECK: Module scope: host
!CHECK: op.shared., PUBLIC: UserReductionDetails TYPE(t_int) TYPE(t_loc)
!CHECK: t_int, PUBLIC: Use from t_int in m_int
!CHECK: t_loc, PUBLIC: DerivedType components: val

module m_int
  type :: t_int
    integer :: val = 0
  end type
  interface operator(.shared.)
    module procedure add_int
  end interface
  !$omp declare reduction(.shared.:t_int:omp_out%val=omp_out%val+omp_in%val) &
  !$omp   initializer(omp_priv=t_int(0))
contains
  type(t_int) function add_int(a, b)
    type(t_int), intent(in) :: a, b
    add_int%val = a%val + b%val
  end function
end module

module host
  use m_int, only: t_int, operator(.shared.)   ! merge in the t_int reduction
  type :: t_loc
    real :: val = 0.0
  end type
  interface operator(.shared.)
    module procedure add_loc
  end interface
  !$omp declare reduction(.shared.:t_loc:omp_out%val=omp_out%val+omp_in%val) &
  !$omp   initializer(omp_priv=t_loc(0.0))
contains
  type(t_loc) function add_loc(a, b)
    type(t_loc), intent(in) :: a, b
    add_loc%val = a%val + b%val
  end function
  subroutine s()
    type(t_int) :: x
    integer :: i
    x = t_int(0)
    !$omp parallel do reduction(.shared.:x)
    do i = 1, 10
      x%val = x%val + 1
    end do
    !$omp end parallel do
  end subroutine
end module
