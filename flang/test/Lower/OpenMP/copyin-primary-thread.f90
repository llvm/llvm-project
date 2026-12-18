! Test that COPYIN does not copy on the primary thread. The copies of all the
! list items of a construct are guarded by one comparison of the storage of the
! encountering thread's variable and of the threadprivate copy (they are the
! same on the primary thread), and the barrier follows the guard.

! RUN: bbc -fopenmp -emit-hlfir %s -o - | FileCheck %s
! RUN: %flang_fc1 -emit-hlfir -fopenmp %s -o - | FileCheck %s

module copyin_final_mod
  type :: leaf
    integer :: v
  contains
    final :: leaf_final
  end type
  type :: holder
    type(leaf), allocatable :: c
  end type
contains
  subroutine leaf_final(l)
    type(leaf), intent(inout) :: l
  end subroutine
end module

! An allocatable derived type whose allocatable component has a FINAL
! subroutine: an assignment on the primary thread would deallocate and finalize
! the component while the other threads copy from it.
! CHECK-LABEL: func.func @_QPalloc_final_comp()
! CHECK:         %[[HOST_TP:.*]] = omp.threadprivate %{{.*}} : !fir.ref<!fir.box<!fir.heap<!fir.type<_QMcopyin_final_modTholder{{.*}}>>>>
! CHECK:         %[[HOST:.*]]:2 = hlfir.declare %[[HOST_TP]] {{.*}}fortran_attrs<allocatable>
! CHECK:         omp.parallel {
! CHECK:           %[[PRIV_TP:.*]] = omp.threadprivate
! CHECK:           %[[PRIV:.*]]:2 = hlfir.declare %[[PRIV_TP]] {{.*}}fortran_attrs<allocatable>
! CHECK:           %[[HOST_ADDR:.*]] = fir.convert %[[HOST]]#0 : (!fir.ref<!fir.box<!fir.heap<{{.*}}>>>) -> index
! CHECK:           %[[PRIV_ADDR:.*]] = fir.convert %[[PRIV]]#0 : (!fir.ref<!fir.box<!fir.heap<{{.*}}>>>) -> index
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK:           fir.if %[[NOT_PRIMARY]] {
! CHECK:             fir.if %{{.*}} {
! CHECK:               hlfir.assign %{{.*}} to %[[PRIV]]#0 realloc
! CHECK:             } else {
! CHECK:               fir.call @_FortranAAllocatableDeallocate
! CHECK-NEXT:        {{^ *}}}
! CHECK-NEXT:        {{^ *}}}
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
subroutine alloc_final_comp()
  use copyin_final_mod
  type(holder), allocatable, save :: x
  !$omp threadprivate(x)
  !$omp parallel copyin(x)
  call use_holder(x)
  !$omp end parallel
end subroutine

! Two variables in one clause: one comparison, on the first list item, guards
! both copies.
! CHECK-LABEL: func.func @_QPtwo_vars()
! CHECK:         omp.parallel {
! CHECK:           %[[A:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFtwo_varsEa")
! CHECK:           %[[B:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFtwo_varsEb")
! CHECK:           %[[HOST_ADDR:.*]] = fir.convert %{{.*}}#0 : (!fir.ref<i32>) -> index
! CHECK:           %[[PRIV_ADDR:.*]] = fir.convert %[[A]]#0 : (!fir.ref<i32>) -> index
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK-NEXT:      fir.if %[[NOT_PRIMARY]] {
! CHECK-NOT:         arith.cmpi
! CHECK:             hlfir.assign %{{.*}} to %[[A]]#0 : i32, !fir.ref<i32>
! CHECK-NOT:         arith.cmpi
! CHECK:             hlfir.assign %{{.*}} to %[[B]]#0 : i32, !fir.ref<i32>
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
subroutine two_vars()
  integer, save :: a, b
  !$omp threadprivate(a, b)
  !$omp parallel copyin(a, b)
  call use_ints(a, b)
  !$omp end parallel
end subroutine

! Arrays with a non-default lower bound have a box as their HLFIR base:
! compare the raw storage instead. The second construct used to fail to lower
! (an invalid conversion of a box to an integer).
! CHECK-LABEL: func.func @_QPlower_bounds()
! CHECK:         omp.parallel {
! CHECK:           %[[A:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFlower_boundsEa") : {{.*}} -> (!fir.box<!fir.array<4xi32>>, !fir.ref<!fir.array<4xi32>>)
! CHECK:           %[[HOST_ADDR:.*]] = fir.convert %{{.*}}#1 : (!fir.ref<!fir.array<4xi32>>) -> index
! CHECK:           %[[PRIV_ADDR:.*]] = fir.convert %[[A]]#1 : (!fir.ref<!fir.array<4xi32>>) -> index
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK-NEXT:      fir.if %[[NOT_PRIMARY]] {
! CHECK-NEXT:        hlfir.assign %{{.*}} to %[[A]]#0 : !fir.box<!fir.array<4xi32>>, !fir.box<!fir.array<4xi32>>
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
! CHECK:         omp.parallel {
! CHECK:           %[[X:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFlower_boundsEx")
! CHECK:           %[[HOST_ADDR:.*]] = fir.convert %{{.*}}#1 : (!fir.ref<!fir.array<2x!fir.type<_QFlower_boundsTt{{.*}}>>>) -> index
! CHECK:           %[[PRIV_ADDR:.*]] = fir.convert %[[X]]#1 : (!fir.ref<!fir.array<2x!fir.type<_QFlower_boundsTt{{.*}}>>>) -> index
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK-NEXT:      fir.if %[[NOT_PRIMARY]] {
! CHECK-NEXT:        hlfir.assign %{{.*}} to %[[X]]#0 temporary_lhs
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
subroutine lower_bounds()
  type t
    integer, allocatable :: a(:)
  end type t
  integer, save :: a(0:3)
  type(t), save :: x(0:1)
  !$omp threadprivate(a, x)
  !$omp parallel copyin(a)
  call use_int_array(a)
  !$omp end parallel
  !$omp parallel copyin(x)
  x(0)%a = 1
  !$omp end parallel
end subroutine

! POINTER: compare the descriptor slots, then copy the descriptor.
! CHECK-LABEL: func.func @_QPscalar_pointer()
! CHECK:         %[[HOST_TP:.*]] = omp.threadprivate %{{.*}} : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:         %[[HOST:.*]]:2 = hlfir.declare %[[HOST_TP]] uniq_name("_QFscalar_pointerEp") fortran_attrs<pointer>
! CHECK:         omp.parallel {
! CHECK:           %[[PRIV:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFscalar_pointerEp") fortran_attrs<pointer>
! CHECK:           %[[HOST_ADDR:.*]] = fir.convert %[[HOST]]#0 : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> index
! CHECK:           %[[PRIV_ADDR:.*]] = fir.convert %[[PRIV]]#0 : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> index
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK-NEXT:      fir.if %[[NOT_PRIMARY]] {
! CHECK-NEXT:        %[[DESC:.*]] = fir.load %[[HOST]]#0 : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK-NEXT:        fir.store %[[DESC]] to %[[PRIV]]#0 : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
subroutine scalar_pointer()
  integer, pointer, save :: p
  !$omp threadprivate(p)
  !$omp parallel copyin(p)
  call use_int_ptr(p)
  !$omp end parallel
end subroutine

! COMMON: a member at a nonzero offset listed first decides for the construct,
! and a list item that follows a COMMON block is copied too.
! CHECK-LABEL: func.func @_QPcommon_members()
! CHECK:         %[[CMN:.*]] = omp.threadprivate %{{.*}} : !fir.ref<!fir.array<8xi8>> -> !fir.ref<!fir.array<8xi8>>
! CHECK:         %[[HOST_K1:.*]]:2 = hlfir.declare %{{.*}} storage(%[[CMN]][0]) uniq_name("_QFcommon_membersEk1")
! CHECK:         %[[HOST_K2:.*]]:2 = hlfir.declare %{{.*}} storage(%[[CMN]][4]) uniq_name("_QFcommon_membersEk2")
! CHECK:         omp.parallel {
! CHECK:           %[[K2:.*]]:2 = hlfir.declare %{{.*}} storage(%{{.*}}[4]) uniq_name("_QFcommon_membersEk2")
! CHECK:           %[[MV:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFcommon_membersEmv")
! CHECK:           %[[HOST_ADDR:.*]] = fir.convert %[[HOST_K2]]#0 : (!fir.ref<i32>) -> index
! CHECK:           %[[PRIV_ADDR:.*]] = fir.convert %[[K2]]#0 : (!fir.ref<i32>) -> index
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK-NEXT:      fir.if %[[NOT_PRIMARY]] {
! CHECK:             hlfir.assign %{{.*}} to %[[K2]]#0 : i32, !fir.ref<i32>
! CHECK:             hlfir.assign %{{.*}} to %[[MV]]#0 : i32, !fir.ref<i32>
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
! CHECK:         omp.parallel {
! CHECK:           %[[K1:.*]]:2 = hlfir.declare %{{.*}} storage(%{{.*}}[0]) uniq_name("_QFcommon_membersEk1")
! CHECK:           %[[K2:.*]]:2 = hlfir.declare %{{.*}} storage(%{{.*}}[4]) uniq_name("_QFcommon_membersEk2")
! CHECK:           %[[MV:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFcommon_membersEmv")
! CHECK:           %[[HOST_ADDR:.*]] = fir.convert %[[HOST_K1]]#0 : (!fir.ref<i32>) -> index
! CHECK:           %[[PRIV_ADDR:.*]] = fir.convert %[[K1]]#0 : (!fir.ref<i32>) -> index
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK-NEXT:      fir.if %[[NOT_PRIMARY]] {
! CHECK:             hlfir.assign %{{.*}} to %[[K1]]#0 : i32, !fir.ref<i32>
! CHECK:             hlfir.assign %{{.*}} to %[[K2]]#0 : i32, !fir.ref<i32>
! CHECK:             hlfir.assign %{{.*}} to %[[MV]]#0 : i32, !fir.ref<i32>
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
subroutine common_members()
  integer :: k1, k2
  integer, save :: mv
  common /cmn/ k1, k2
  !$omp threadprivate(/cmn/, mv)
  !$omp parallel copyin(k2, mv)
  call use_ints(k2, mv)
  !$omp end parallel
  !$omp parallel copyin(/cmn/, mv)
  call use_ints(k1, mv)
  !$omp end parallel
end subroutine

! Nested PARALLEL: in the inner construct, the comparison and the copy both
! use the outer region's threadprivate copy, which is the encountering
! thread's variable.
! CHECK-LABEL: func.func @_QPnested()
! CHECK:         omp.parallel {
! CHECK:           %[[OUTER:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFnestedEn")
! CHECK:           omp.barrier
! CHECK:           omp.parallel {
! CHECK:             %[[INNER:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFnestedEn")
! CHECK:             %[[HOST_ADDR:.*]] = fir.convert %[[OUTER]]#0 : (!fir.ref<i32>) -> index
! CHECK:             %[[PRIV_ADDR:.*]] = fir.convert %[[INNER]]#0 : (!fir.ref<i32>) -> index
! CHECK:             %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %[[HOST_ADDR]], %[[PRIV_ADDR]] : index
! CHECK-NEXT:        fir.if %[[NOT_PRIMARY]] {
! CHECK-NEXT:          %[[VAL:.*]] = fir.load %[[OUTER]]#0 : !fir.ref<i32>
! CHECK-NEXT:          hlfir.assign %[[VAL]] to %[[INNER]]#0 : i32, !fir.ref<i32>
! CHECK-NEXT:        {{^ *}}}
! CHECK-NEXT:        omp.barrier
subroutine nested()
  integer, save :: n
  !$omp threadprivate(n)
  !$omp parallel copyin(n)
  !$omp parallel copyin(n)
  call use_int(n)
  !$omp end parallel
  !$omp end parallel
end subroutine

! PARALLEL WORKSHARE: the guarded copy and the barrier come before the
! workshare construct.
! CHECK-LABEL: func.func @_QPworkshare()
! CHECK:         omp.parallel {
! CHECK:           %[[W:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFworkshareEw")
! CHECK:           %[[NOT_PRIMARY:.*]] = arith.cmpi ne, %{{.*}}, %{{.*}} : index
! CHECK-NEXT:      fir.if %[[NOT_PRIMARY]] {
! CHECK:             hlfir.assign %{{.*}} to %[[W]]#0 : i32, !fir.ref<i32>
! CHECK-NEXT:      {{^ *}}}
! CHECK-NEXT:      omp.barrier
! CHECK-NEXT:      omp.workshare {
subroutine workshare()
  integer, save :: w
  integer :: arr(10)
  !$omp threadprivate(w)
  !$omp parallel workshare copyin(w)
  arr = 1
  !$omp end parallel workshare
end subroutine
