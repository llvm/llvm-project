! RUN: %flang_fc1 -emit-hlfir -fopenmp %s -o - | FileCheck %s

! Ensure a module and local variable with the same name generate two separate
! threadprivate references in the parallel region.
! CHECK-LABEL: func.func private @_QMthreadprivate_symbol_identityFouterPinner()
! CHECK: omp.parallel
! CHECK: %[[LOCAL:.*]] = omp.threadprivate
! CHECK-NEXT: %[[LX:.*]]:2 = hlfir.declare %[[LOCAL]] uniq_name("_QMthreadprivate_symbol_identityFouterFinnerEx")
! CHECK: %[[MODULE:.*]] = omp.threadprivate
! CHECK-NEXT: %[[MX:.*]]:2 = hlfir.declare %[[MODULE]] uniq_name("_QMthreadprivate_symbol_identityEx")
! CHECK: %[[VALUE:.*]] = fir.load %[[MX]]#0
! CHECK: hlfir.assign %[[VALUE]] to %[[LX]]#0
! CHECK: return
module threadprivate_symbol_identity
  integer :: x = 7
  !$omp threadprivate(x)
contains
  subroutine outer()
    integer :: f
    f() = x
    call inner()
  contains
    subroutine inner()
      integer, save :: x
      !$omp threadprivate(x)
      !$omp parallel
        x = f()
      !$omp end parallel
    end subroutine
  end subroutine
end module

! Renamed USE aliases of one variable share a single region-local binding.
! CHECK-LABEL: func.func @_QPthreadprivate_symbol_aliases()
! CHECK: omp.parallel {
! CHECK-NEXT: %[[PRIVATE:.*]] = omp.threadprivate
! CHECK-NEXT: %[[X:.*]]:2 = hlfir.declare %[[PRIVATE]] uniq_name("_QMthreadprivate_symbol_identityEx")
! CHECK-NEXT: %[[VALUE:.*]] = fir.load %[[X]]#0
! CHECK-NEXT: %[[ONE:.*]] = arith.constant 1 : i32
! CHECK-NEXT: %[[SUM:.*]] = arith.addi %[[VALUE]], %[[ONE]]
! CHECK-NEXT: hlfir.assign %[[SUM]] to %[[X]]#0
! CHECK-NEXT: omp.terminator
subroutine threadprivate_symbol_aliases()
  use threadprivate_symbol_identity, only: a => x, b => x
  !$omp parallel
    a = b + 1
  !$omp end parallel
end subroutine
