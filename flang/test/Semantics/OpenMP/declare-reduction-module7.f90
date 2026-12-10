!RUN: %python %S/../test_modfile.py %s %flang_fc1 -fopenmp -fopenmp-version=60

module m
  !$omp declare_reduction(fred: integer : omp_out = omp_in)
end

module k
  !$omp declare_reduction(fred: real : omp_out = omp_in)
end

module d
  use m
  use k
end

!Expect: m.mod
!module m
!!$OMPDECLARE_REDUCTION(fred:INTEGER:omp_out=omp_in)
!end

!Expect: k.mod
!module k
!!$OMPDECLARE_REDUCTION(fred:REAL:omp_out=omp_in)
!end

!Make sure d uses both modules.

!Expect: d.mod
!module d
!use m
!use k
!end
