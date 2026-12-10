!RUN: rm -rf %t && split-file %s %t && cd %t
!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 defs.f90
!RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 facade.f90
!RUN: %flang_fc1 -fdebug-dump-symbols -fopenmp -fopenmp-version=60 user.f90 2>&1 | FileCheck user.f90

!Check that the "count" variable in the main program is not the one from the
!defs module.

!--- defs.f90
module defs
  integer :: count = 42
  type :: t
    integer :: v = 0
  end type
  !$omp declare reduction(myred : t : omp_out%v = omp_out%v + omp_in%v) &
  !$omp   initializer(omp_priv = t(0))
end module

!--- facade.f90
module facade
  use defs, only: t
end module

!--- user.f90
!CHECK: MainProgram scope
!CHECK: count (Implicit){{.*}}type: REAL(4)
program user
  use facade
  count = 2.5
  print *, count
end program
