! RUN: split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=52 -J%t %t/declare-target-device-globals.f90
! RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=52 -J%t %t/declare-target-device-use.f90 2>&1 | FileCheck %s

!--- declare-target-device-globals.f90
module declare_target_device_globals
  implicit none
  real :: marked
  real :: marked_enter
  real :: unmarked
  real :: listed_unmarked
  real :: nohost_unmarked
  real :: host_only_unmarked
  real :: private_unmarked
  real :: firstprivate_unmarked
  real :: internal_unmarked
  real :: nested_host_unmarked
  real :: nested_nohost_unmarked
  real, parameter :: c = 1.0

  !$omp declare target(marked)
  !$omp declare target enter(marked_enter)
end module

!--- declare-target-device-use.f90
module declare_target_device_use
  use declare_target_device_globals
  implicit none

contains
  subroutine uses_marked(x)
    !$omp declare target
    real :: x
    ! CHECK-NOT: warning: Variable 'marked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    x = marked
  end subroutine

  subroutine uses_marked_enter(x)
    !$omp declare target
    real :: x
    ! CHECK-NOT: warning: Variable 'marked_enter' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    x = marked_enter
  end subroutine

  subroutine uses_unmarked(x)
    !$omp declare target
    real :: x
    real :: local
    local = x
    ! CHECK: warning: Variable 'unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    x = unmarked + local + c
  end subroutine

  subroutine listed_uses_unmarked(x)
    !$omp declare target enter(listed_uses_unmarked)
    real :: x
    ! CHECK: warning: Variable 'listed_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    x = listed_unmarked
  end subroutine

  subroutine nohost_uses_unmarked(x)
    !$omp declare target enter(nohost_uses_unmarked) device_type(nohost)
    real :: x
    ! CHECK: warning: Variable 'nohost_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    x = nohost_unmarked
  end subroutine

  subroutine host_only_uses_unmarked(x)
    !$omp declare target enter(host_only_uses_unmarked) device_type(host)
    real :: x
    ! CHECK-NOT: warning: Variable 'host_only_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    x = host_only_unmarked
  end subroutine

  subroutine private_clause_does_not_warn(x)
    !$omp declare target
    real :: x
    ! CHECK-NOT: warning: Variable 'private_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    !$omp parallel private(private_unmarked)
      x = 1.0
    !$omp end parallel
  end subroutine

  subroutine firstprivate_clause_warns(x)
    !$omp declare target
    real :: x
    ! CHECK: warning: Variable 'firstprivate_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
    !$omp parallel firstprivate(firstprivate_unmarked)
      x = 1.0
    !$omp end parallel
  end subroutine

  subroutine outer_with_internal(x)
    !$omp declare target
    real :: x
    call inner()
  contains
    subroutine inner()
      ! CHECK: warning: Variable 'internal_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
      x = internal_unmarked
    end subroutine
  end subroutine

  subroutine outer_nohost_inner_host(x)
    !$omp declare target enter(outer_nohost_inner_host) device_type(nohost)
    real :: x
  contains
    subroutine inner_host()
      !$omp declare target enter(inner_host) device_type(host)
      ! CHECK-NOT: warning: Variable 'nested_host_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
      x = nested_host_unmarked
    end subroutine
  end subroutine

  subroutine outer_host_inner_nohost(x)
    !$omp declare target enter(outer_host_inner_nohost) device_type(host)
    real :: x
  contains
    subroutine inner_nohost()
      !$omp declare target enter(inner_nohost) device_type(nohost)
      ! CHECK: warning: Variable 'nested_nohost_unmarked' is referenced from an OpenMP DECLARE TARGET procedure but is not marked DECLARE TARGET [-Wopenmp-usage]
      x = nested_nohost_unmarked
    end subroutine
  end subroutine
end module
