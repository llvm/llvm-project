!RUN: %python %S/../test_errors.py %s %flang -fopenmp -fopenmp-version=60

!Delete this test after the mangling scheme for reductions is updated
!to mangle all names. At the moment just check that the conflict is
!handled gracefully.

module m
  !ERROR: The name 'fred' has already been declared
  !$omp declare_reduction(fred : integer : omp_out = omp_in)
end

module k
  integer :: fred
end

program p
  use k
  use m
end

