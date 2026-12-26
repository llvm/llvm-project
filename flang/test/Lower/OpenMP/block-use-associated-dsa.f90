! RUN: %flang_fc1 -emit-hlfir -fopenmp %s -o - | FileCheck %s

! A name use-associated in a nested BLOCK denotes a different entity than a
! like-named symbol declared in the enclosing scoping unit. References inside
! the BLOCK must keep binding to the use-associated module variable, and that
! variable's data-sharing attribute must be determined from the enclosing
! construct's default clause, independently of the host symbol.
!
! These are regression tests for a bug where the module variable was left
! shared under default(private), because DSA resolution matched the two
! same-named entities by name instead of by symbol.

! Privatizer recipes are emitted before the functions that use them.
! default(firstprivate) gives the module variable a copy region.
! CHECK-DAG: omp.private {type = firstprivate} @[[MOD_FIRST:.*m_firstprivateEi_firstprivate.*]] : i32 copy {
! CHECK-DAG:   ^bb0(%[[CS:.*]]: !fir.ref<i32>, %[[CD:.*]]: !fir.ref<i32>):
! CHECK-DAG:     %[[CV:.*]] = fir.load %[[CS]] : !fir.ref<i32>
! CHECK-DAG:     hlfir.assign %[[CV]] to %[[CD]] : i32, !fir.ref<i32>
! default(private) gives it a plain private recipe.
! CHECK-DAG: omp.private {type = private} @[[MOD_PRIV:.*m_privateEi_private.*]] : i32

! Neither default(shared) nor the absence of a default clause may privatize it.
! CHECK-NOT: omp.private {type = {{.*}} @{{.*}}m_sharedEi
! CHECK-NOT: omp.private {type = {{.*}} @{{.*}}m_no_defaultEi

module m_no_default
  integer :: i = 111
end module

subroutine no_default_clause()
  implicit none
  integer :: i
  !$omp parallel
  i = 222
  block
    use m_no_default, only: i
    print *, i
  end block
  !$omp end parallel
end subroutine

! Without a default clause the host variable is shared and the module variable
! is accessed through its global.
! CHECK-LABEL: func.func @_QPno_default_clause()
! CHECK:         %[[HOST:.*]] = fir.alloca i32 <{bindc_name = "i"
! CHECK:         %[[HOST_DECL:.*]]:2 = hlfir.declare %[[HOST]] uniq_name("_QFno_default_clauseEi")
! CHECK:         omp.parallel {
! The assignment before the BLOCK refers to the host variable.
! CHECK:           hlfir.assign %{{.*}} to %[[HOST_DECL]]#0 : i32, !fir.ref<i32>
! The BLOCK refers to the use-associated module variable, not to the host one.
! CHECK:           %[[MOD:.*]] = fir.address_of(@_QMm_no_defaultEi) : !fir.ref<i32>
! CHECK:           %[[MOD_DECL:.*]]:2 = hlfir.declare %[[MOD]] uniq_name("_QMm_no_defaultEi")
! CHECK:           %[[PRINTED:.*]] = fir.load %[[MOD_DECL]]#0 : !fir.ref<i32>
! CHECK:         omp.terminator

module m_private
  integer :: i = 111
end module

subroutine default_private_clause()
  implicit none
  real :: i
  !$omp parallel default(private)
  i = 222.0
  block
    use m_private, only: i
    print *, i
  end block
  !$omp end parallel
end subroutine

! default(private) applies to the use-associated module variable as well: it is
! a separate entity from the host 'i', so both are privatized, each with its own
! recipe and its own entry in the parallel region's private list.
! CHECK-LABEL: func.func @_QPdefault_private_clause()
! CHECK:         %[[HOST:.*]] = fir.alloca f32 <{bindc_name = "i"
! CHECK:         %[[HOST_DECL:.*]]:2 = hlfir.declare %[[HOST]] uniq_name("_QFdefault_private_clauseEi")
! CHECK:         %[[MOD:.*]] = fir.address_of(@_QMm_privateEi) : !fir.ref<i32>
! CHECK:         %[[MOD_DECL:.*]]:2 = hlfir.declare %[[MOD]] uniq_name("_QMm_privateEi")
! CHECK:         omp.parallel private(@{{.*}}Ei_private_f32 %[[HOST_DECL]]#0 -> %{{.*}}, @[[MOD_PRIV]] %[[MOD_DECL]]#0 -> %{{.*}} : !fir.ref<f32>, !fir.ref<i32>) {
! Inside the region the BLOCK reads the private copy of the module variable.
! CHECK:           %[[MOD_BODY_DECL:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QMm_privateEi")
! CHECK:           %[[PRINTED:.*]] = fir.load %[[MOD_BODY_DECL]]#0 : !fir.ref<i32>
! CHECK:         omp.terminator

module m_firstprivate
  integer :: i = 111
end module

subroutine default_firstprivate_clause()
  implicit none
  real :: i
  !$omp parallel default(firstprivate)
  i = 222.0
  block
    use m_firstprivate, only: i
    print *, i
  end block
  !$omp end parallel
end subroutine

! The module variable gets its own firstprivate recipe and private argument.
! CHECK-LABEL: func.func @_QPdefault_firstprivate_clause()
! CHECK:         %[[MOD:.*]] = fir.address_of(@_QMm_firstprivateEi) : !fir.ref<i32>
! CHECK:         %[[MOD_DECL:.*]]:2 = hlfir.declare %[[MOD]] uniq_name("_QMm_firstprivateEi")
! CHECK:         omp.parallel private(@{{.*}}Ei_firstprivate_f32 %{{.*}}, @[[MOD_FIRST]] %[[MOD_DECL]]#0 -> %{{.*}} : !fir.ref<f32>, !fir.ref<i32>) {
! CHECK:         omp.terminator

module m_shared
  integer :: i = 111
end module

subroutine default_shared_clause()
  implicit none
  real :: i
  !$omp parallel default(shared)
  i = 222.0
  block
    use m_shared, only: i
    print *, i
  end block
  !$omp end parallel
end subroutine

! default(shared) keeps the module variable shared: the parallel region takes no
! private arguments and the BLOCK accesses the global directly.
! CHECK-LABEL: func.func @_QPdefault_shared_clause()
! CHECK:         %[[HOST:.*]] = fir.alloca f32 <{bindc_name = "i"
! CHECK:         %[[HOST_DECL:.*]]:2 = hlfir.declare %[[HOST]] uniq_name("_QFdefault_shared_clauseEi")
! CHECK:         omp.parallel {
! CHECK:           hlfir.assign %{{.*}} to %[[HOST_DECL]]#0 : f32, !fir.ref<f32>
! CHECK:           %[[MOD:.*]] = fir.address_of(@_QMm_sharedEi) : !fir.ref<i32>
! CHECK:           %[[MOD_DECL:.*]]:2 = hlfir.declare %[[MOD]] uniq_name("_QMm_sharedEi")
! CHECK:           %[[PRINTED:.*]] = fir.load %[[MOD_DECL]]#0 : !fir.ref<i32>
! CHECK:         omp.terminator

! Privatizing the module variable in a nested BLOCK must not change the module
! variable itself: it keeps its global definition and initializer.
! CHECK:       fir.global @_QMm_no_defaultEi : i32 {
! CHECK:         %[[INIT:.*]] = arith.constant 111 : i32
! CHECK:         fir.has_value %[[INIT]] : i32
! CHECK:       fir.global @_QMm_privateEi : i32 {
! CHECK:         %[[INIT:.*]] = arith.constant 111 : i32
! CHECK:         fir.has_value %[[INIT]] : i32
! CHECK:       fir.global @_QMm_firstprivateEi : i32 {
! CHECK:         %[[INIT:.*]] = arith.constant 111 : i32
! CHECK:         fir.has_value %[[INIT]] : i32
! CHECK:       fir.global @_QMm_sharedEi : i32 {
! CHECK:         %[[INIT:.*]] = arith.constant 111 : i32
! CHECK:         fir.has_value %[[INIT]] : i32
