! RUN: %flang_fc1 -fopenmp -fopenmp-version=52 -emit-hlfir %s -o - | FileCheck %s

module spec_context
contains
  ! Specification expressions are lowered before any current evaluation.
  ! The caller comes first to avoid reusing a previous procedure's evaluation.
  ! CHECK-LABEL: func.func @_QMspec_contextPfirst(
  ! CHECK-NOT: fir.call @_QMspec_contextP{{bound|parallel_replacement}}(
  ! CHECK: fir.call @_QMspec_contextPreplacement(
  ! CHECK-NOT: fir.call @_QMspec_contextP{{replacement|parallel_replacement}}(
  ! CHECK: fir.call @_QMspec_contextPunmatched(
  ! CHECK-NOT: fir.call @_QMspec_contextP{{bound|parallel_replacement}}(
  ! CHECK: return
  subroutine first(n)
    integer, intent(in) :: n
    integer :: a(bound(n)), b(unmatched(n))
    print *, size(a), size(b)
  end subroutine

  pure integer function bound(n)
    integer, intent(in) :: n
    !$omp declare variant(replacement) match(implementation={vendor(llvm)})
    bound = n
  end function

  pure integer function unmatched(n)
    integer, intent(in) :: n
    !$omp declare variant(parallel_replacement) match(construct={parallel})
    unmatched = n
  end function

  pure integer function replacement(n)
    integer, intent(in) :: n
    replacement = n
  end function

  pure integer function parallel_replacement(n)
    integer, intent(in) :: n
    parallel_replacement = n
  end function

  ! The same call inside PARALLEL selects the variant.
  ! CHECK-LABEL: func.func @_QMspec_contextPin_parallel(
  ! CHECK: omp.parallel
  ! CHECK: fir.call @_QMspec_contextPparallel_replacement(
  ! CHECK: return
  subroutine in_parallel(n, m)
    integer, intent(in) :: n
    integer, intent(out) :: m
    !$omp parallel
    m = unmatched(n)
    !$omp end parallel
  end subroutine

  ! A later procedure's prologue also starts with an empty construct context.
  ! CHECK-LABEL: func.func @_QMspec_contextPlast(
  ! CHECK-NOT: fir.call @_QMspec_contextP{{bound|parallel_replacement}}(
  ! CHECK: fir.call @_QMspec_contextPreplacement(
  ! CHECK-NOT: fir.call @_QMspec_contextP{{replacement|parallel_replacement}}(
  ! CHECK: fir.call @_QMspec_contextPunmatched(
  ! CHECK-NOT: fir.call @_QMspec_contextP{{bound|parallel_replacement}}(
  ! CHECK: return
  subroutine last(n)
    integer, intent(in) :: n
    integer :: a(bound(n)), b(unmatched(n))
    print *, size(a), size(b)
  end subroutine
end module
