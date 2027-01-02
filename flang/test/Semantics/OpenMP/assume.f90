! RUN: split-file --leading-lines %s %t
! RUN: %python %S/../test_errors.py %t/common.f90 %flang -fopenmp -fopenmp-version=51
! RUN: %python %S/../test_errors.py %t/common.f90 %flang -fopenmp -fopenmp-version=52
! RUN: %python %S/../test_errors.py %t/directive-forms.f90 %flang -fopenmp -fopenmp-version=52
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=52 %t/mixed-warnings.f90 -o %t/mixed.mlir 2>%t/mixed.log
! RUN: FileCheck %s --check-prefix=MIXED --implicit-check-not='[-Wout-of-bounds-subscripts]' < %t/mixed.log
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 %t/metadirective.f90 -o %t/meta.mlir 2>%t/meta.log
! RUN: FileCheck %s --check-prefix=META -DLABEL=warning '-DFLAG=[-Wopenmp-usage]' --implicit-check-not='may violate an enclosing ASSUME NO_OPENMP assumption' < %t/meta.log
! RUN: not %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 -Werror -Wno-experimental-option %t/metadirective.f90 -o %t/meta.mlir 2>&1 | FileCheck %s --check-prefix=META -DLABEL=error '-DFLAG=[-Werror,-Wopenmp-usage]'
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 -Wno-openmp-usage %t/metadirective.f90 -o %t/meta.mlir 2>%t/meta-quiet.log
! RUN: FileCheck %s --check-prefix=QUIET --allow-empty < %t/meta-quiet.log
! RUN: not %flang_fc1 -emit-fir -fopenmp -fopenmp-version=60 -Werror -Wno-experimental-option %t/parallel-variant.f90 -o %t/parallel.fir 2>&1 | FileCheck %s --check-prefix=FULL
! RUN: not bbc -emit-hlfir -fopenmp -fopenmp-version=60 -Werror %t/parallel-variant.f90 -o - 2>&1 | \
! RUN:   FileCheck %s --check-prefixes=FULL,BBC -DINPUT=%t/parallel-variant.f90
! RUN: %flang_fc1 -emit-fir -fopenmp-simd -fopenmp-version=60 -Werror -Wno-experimental-option %t/parallel-variant.f90 -o %t/parallel.fir 2>%t/simd.log
! RUN: FileCheck %s --check-prefix=QUIET --allow-empty < %t/simd.log
! RUN: not %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=51 %t/pure.f90 2>&1 | FileCheck %s --check-prefix=PURE51
! RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=52 %t/pure.f90
! RUN: %python %S/../test_errors.py %t/conditional.f90 %flang -fopenmp -fopenmp-version=60
! RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=51 %t/version.f90 2>&1 | FileCheck %s --check-prefix=VERSION
! RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=52 %t/version.f90 2>&1 | FileCheck %s --check-prefix=VERSION

! PURE51: The OpenMP directive 'ASSUME' is not allowed in a PURE procedure
! VERSION: An argument to NO_OPENMP is an OpenMP v6.0 feature, try -fopenmp-version=60
! QUIET-NOT: may violate an enclosing ASSUME NO_OPENMP assumption

!--- common.f90
subroutine valid_assume_no_openmp(value)
  integer :: value
  !$omp assume no_openmp
  block
    value = 1
  end block
  !$omp assume no_openmp holds(value > 0)
    value = 2
  !$omp end assume
  !$omp assume holds(value > 0) no_openmp
  block
    !$omp assume no_openmp
      value = 3
    !$omp end assume
  end block
end subroutine valid_assume_no_openmp

subroutine parallel_in_assume_no_openmp(value)
  integer :: value
  !$omp assume no_openmp
  block
    !WARNING: The PARALLEL directive may violate an enclosing ASSUME NO_OPENMP assumption [-Wopenmp-usage]
    !$omp parallel
    call external_helper(value)
    !$omp end parallel
  end block
  !$omp end assume
end subroutine parallel_in_assume_no_openmp

subroutine duplicate_assume_no_openmp
  !ERROR: At most one NO_OPENMP clause can appear on ASSUME directive
  !$omp assume no_openmp no_openmp
  block
  end block
end subroutine duplicate_assume_no_openmp

!--- directive-forms.f90
subroutine executable_directives_in_assume(extent)
  integer :: extent
  integer, allocatable :: values(:)
  !$omp assume no_openmp
  block
    continue
    !WARNING: The ERROR directive may violate an enclosing ASSUME NO_OPENMP assumption [-Wopenmp-usage]
    !$omp error at(execution) severity(warning)

    !WARNING: The ALLOCATE directive may violate an enclosing ASSUME NO_OPENMP assumption [-Wopenmp-usage]
    !WARNING: The executable form of the OpenMP ALLOCATE directive has been deprecated, please use ALLOCATORS instead [-Wopenmp-usage]
    !$omp allocate(values) allocator(4_8)
    allocate(values(extent))

    !ERROR: compile-time diagnostic
    !$omp error at(compilation) message("compile-time diagnostic")
  end block
  !$omp end assume
end subroutine executable_directives_in_assume

!--- mixed-warnings.f90
subroutine mixed_warnings(a)
  real :: a(10)
  ! MIXED: mixed-warnings.f90:[[# @LINE + 1]]:{{[0-9]+}}: warning: subscript 12 is greater than upper bound 10 for dimension 1 of array [-Wout-of-bounds-subscripts]
  !$omp target enter data map(to:a(12))
  !$omp assume no_openmp
    ! MIXED: mixed-warnings.f90:[[# @LINE + 1]]:{{[0-9]+}}: warning: {{.*}}[-Wopenmp-usage]
    !$omp metadirective otherwise(taskwait)
  !$omp end assume
end subroutine mixed_warnings

!--- metadirective.f90
subroutine metadirectives_in_assume(flag)
  logical :: flag
  !$omp assume no_openmp
  block
    ! META: metadirective.f90:[[# @LINE + 1]]:{{[0-9]+}}: [[LABEL]]: The BARRIER variant of METADIRECTIVE may violate an enclosing ASSUME NO_OPENMP assumption [[FLAG]]
    !$omp metadirective when(user={condition(.true.)}: barrier) otherwise(nothing)
    !$omp metadirective when(user={condition(.true.)}: nothing) otherwise(barrier)
    !$omp assume no_openmp(.false.)
      ! META: metadirective.f90:[[# @LINE + 2]]:{{[0-9]+}}: [[LABEL]]: The TASKWAIT variant of METADIRECTIVE may violate an enclosing ASSUME NO_OPENMP assumption [[FLAG]]
      ! META: metadirective.f90:[[# @LINE + 2]]:{{[0-9]+}}: [[LABEL]]: The BARRIER variant of METADIRECTIVE may violate an enclosing ASSUME NO_OPENMP assumption [[FLAG]]
      !$omp metadirective when(user={condition(flag)}: taskwait) &
      !$omp& otherwise(barrier)
    !$omp end assume

    ! META: metadirective.f90:[[# @LINE + 1]]:{{[0-9]+}}: [[LABEL]]: The PARALLEL variant of METADIRECTIVE may violate an enclosing ASSUME NO_OPENMP assumption [[FLAG]]
    !$omp begin metadirective when(user={condition(flag)}: parallel) otherwise(nothing)
      ! META: metadirective.f90:[[# @LINE + 1]]:{{[0-9]+}}: [[LABEL]]: The BARRIER variant of METADIRECTIVE may violate an enclosing ASSUME NO_OPENMP assumption [[FLAG]]
      !$omp metadirective otherwise(barrier)
    !$omp end metadirective
  end block
  !$omp end assume

  !$omp assume no_openmp(.false.)
    !$omp metadirective otherwise(barrier)
  !$omp end assume
end subroutine metadirectives_in_assume

!--- parallel-variant.f90
subroutine parallel_variant
  !$omp assume no_openmp
  block
    ! FULL: parallel-variant.f90:[[# @LINE + 1]]:{{[0-9]+}}: error: The PARALLEL variant of METADIRECTIVE may violate an enclosing ASSUME NO_OPENMP assumption [-Werror,-Wopenmp-usage]
    !$omp begin metadirective otherwise(parallel)
      call work()
    !$omp end metadirective
  end block
  !$omp end assume
end subroutine parallel_variant
! BBC: bbc{{(\.exe)?}}: lowering errors in [[INPUT]]{{$}}

!--- pure.f90
pure subroutine pure_assume_no_openmp(value)
  integer, intent(inout) :: value
  !$omp assume no_openmp
  block
    value = 4
  end block
end subroutine pure_assume_no_openmp

!--- conditional.f90
pure subroutine valid_conditional_assumptions(value)
  integer, intent(inout) :: value
  logical, parameter :: enabled = .not. .false._1
  !$omp assume no_openmp(enabled) holds(value > 0)
  block
    value = 1
  end block
  !$omp assume holds(value > 0) no_openmp(.false.)
    value = 2
  !$omp end assume
end subroutine valid_conditional_assumptions

subroutine barrier_in_conditional_assumption
  logical, parameter :: enabled = .not. .false._1
  !$omp assume no_openmp(enabled)
    !WARNING: The BARRIER directive may violate an enclosing ASSUME NO_OPENMP assumption [-Wopenmp-usage]
    !$omp barrier
    !$omp assume no_openmp(.false.)
      !WARNING: The BARRIER directive may violate an enclosing ASSUME NO_OPENMP assumption [-Wopenmp-usage]
      !$omp barrier
    !$omp end assume
  !$omp end assume

  !$omp assume no_openmp(.false.)
    !$omp barrier
  !$omp end assume
  !$omp barrier
end subroutine barrier_in_conditional_assumption

subroutine invalid_conditional_assumptions(runtime_flag)
  logical :: runtime_flag
  !ERROR: Must be a constant value
  !$omp assume no_openmp(runtime_flag)
  block
  end block
  !ERROR: Must have LOGICAL type, but is INTEGER(4)
  !$omp assume no_openmp(1)
  block
  end block
  !ERROR: Must be a scalar value, but is a rank-1 array
  !$omp assume no_openmp([.true., .false.])
  block
  end block
  !ERROR: At most one NO_OPENMP clause can appear on ASSUME directive
  !$omp assume no_openmp(.true.) no_openmp(.false.)
  block
  end block
end subroutine invalid_conditional_assumptions

subroutine unsupported_conditional_assumes
  !ERROR: not yet implemented: NO_OPENMP clause with an argument on ASSUMES directive
  !$omp assumes no_openmp(.false.)
end subroutine unsupported_conditional_assumes

!--- version.f90
subroutine conditional_version
  !$omp assume no_openmp(.false.)
  block
  end block
end subroutine conditional_version
