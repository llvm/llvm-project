!RUN: %python %S/../test_errors.py %s %flang -fopenmp -fopenmp-version=45 -Werror -Wno-experimental-option

subroutine f00(x)
  integer :: x(10)
!WARNING: 'iterator' modifier is not allowed on DEPEND clause in OpenMP v4.5, try -fopenmp-version=50 [-Werror,-Wopenmp-future]
  !$omp task depend(iterator(i = 1:10), in: x(i))
  x = 0
  !$omp end task
end
