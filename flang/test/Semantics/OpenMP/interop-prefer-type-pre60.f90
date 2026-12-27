! REQUIRES: openmp_runtime

! RUN: %python %S/../test_errors.py %s %flang_fc1 %openmp_flags -fopenmp-version=51
! RUN: %python %S/../test_errors.py %s %flang_fc1 %openmp_flags -fopenmp-version=52

! OpenMP 5.1 and 5.2 allow the PREFER_TYPE modifier on the INIT clause, with a
! list of foreign runtime identifiers. Preference selectors in braces are new
! in OpenMP 6.0.

subroutine test_prefer_type_string()
  use omp_lib
  integer(omp_interop_kind) :: obj
  !$omp interop init(prefer_type("cuda", "hip"), targetsync: obj)
end subroutine

subroutine test_prefer_type_constant_int()
  use omp_lib
  integer(omp_interop_kind) :: obj
  !$omp interop init(prefer_type(omp_ifr_cuda, omp_ifr_hip), target: obj)
end subroutine

subroutine test_prefer_type_repeated()
  use omp_lib
  integer(omp_interop_kind) :: obj
  !ERROR: 'prefer-type' modifier cannot occur multiple times
  !$omp interop init(prefer_type("cuda"), prefer_type("hip"), target: obj)
end subroutine

subroutine test_prefer_type_selectors()
  use omp_lib
  integer(omp_interop_kind) :: obj
  !WARNING: A preference-selector in the 'prefer-type' modifier is an OpenMP v6.0 feature, try -fopenmp-version=60 [-Wopenmp-future]
  !$omp interop init(prefer_type({fr("cuda"), attr("ompx_a")}), target: obj)
  !WARNING: A preference-selector in the 'prefer-type' modifier is an OpenMP v6.0 feature, try -fopenmp-version=60 [-Wopenmp-future]
  !$omp interop init(prefer_type("cuda", {fr("hip")}), target: obj)
  !WARNING: A preference-selector in the 'prefer-type' modifier is an OpenMP v6.0 feature, try -fopenmp-version=60 [-Wopenmp-future]
  !$omp interop init(prefer_type({attr("ompx_a")}), target: obj)
end subroutine
