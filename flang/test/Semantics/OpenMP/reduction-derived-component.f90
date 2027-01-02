! RUN: %python %S/../test_errors.py %s %flang_fc1 -fopenmp
subroutine intrinsic_reduction
  type local
     integer alpha
  end type local
  type(local) a
!ERROR: A variable that is part of another variable cannot appear on the REDUCTION clause
!$omp parallel reduction(+:a%alpha)
!$omp end parallel
end subroutine intrinsic_reduction

subroutine unresolved_component
  type local
     integer alpha
  end type local
  type(local) a
!ERROR: Component 'missing' not found in derived type 'local'
!$omp parallel reduction(+:a%missing(1:2))
!$omp end parallel
end subroutine unresolved_component

module m
  type base
  end type
  type, extends(base) :: derived
    real r
  end type
end module

program main
  use m
  type(derived) d(2)
!ERROR: A variable that is part of another variable cannot appear on the REDUCTION clause
!ERROR: Reference to 'r' must be a contiguous object
!$omp parallel reduction(+:d%r)
!$omp end parallel
end program
