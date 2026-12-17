! RUN: bbc --strict-fir-volatile-verifier %s -o - | FileCheck %s

! Test that a VOLATILE variable that is a member of an EQUIVALENCE group is
! lowered with a volatile type. The address of an equivalence member is a
! fir.ptr, which must carry the volatility.

! CHECK-LABEL: func.func @_QPscalar_equivalence()
subroutine scalar_equivalence()
  real, volatile :: a, b
  equivalence (a, b)
  b = 1.0
  b = 2.0
end subroutine
! CHECK: %[[CAST:.*]] = fir.volatile_cast %{{.*}} : (!fir.ptr<f32>) -> !fir.ptr<f32, volatile>
! CHECK: %[[B:.*]]:2 = hlfir.declare %[[CAST]] {{.*}}uniq_name("_QFscalar_equivalenceEb") fortran_attrs<volatile> : (!fir.ptr<f32, volatile>, !fir.ref<!fir.array<4xi8>>, !fir.dscope) -> (!fir.ptr<f32, volatile>, !fir.ptr<f32, volatile>)
! CHECK: hlfir.assign %{{.*}} to %[[B]]#0 : f32, !fir.ptr<f32, volatile>
! CHECK: hlfir.assign %{{.*}} to %[[B]]#0 : f32, !fir.ptr<f32, volatile>

! CHECK-LABEL: func.func @_QParray_equivalence()
subroutine array_equivalence()
  integer, volatile :: a(4), b(4)
  equivalence (a, b)
  b(2) = 1
end subroutine
! CHECK: %[[B:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) {{.*}}uniq_name("_QFarray_equivalenceEb") fortran_attrs<volatile> : (!fir.ptr<!fir.array<4xi32>, volatile>, !fir.shape<1>, !fir.ref<!fir.array<16xi8>>, !fir.dscope) -> (!fir.ptr<!fir.array<4xi32>, volatile>, !fir.ptr<!fir.array<4xi32>, volatile>)
! CHECK: %[[ELT:.*]] = hlfir.designate %[[B]]#0 (%{{.*}}) : (!fir.ptr<!fir.array<4xi32>, volatile>, index) -> !fir.ref<i32, volatile>
! CHECK: hlfir.assign %{{.*}} to %[[ELT]] : i32, !fir.ref<i32, volatile>

! CHECK-LABEL: func.func @_QPcommon_equivalence()
subroutine common_equivalence()
  real, volatile :: a, b
  common /c/ a
  equivalence (a, b)
  b = 1.0
end subroutine
! CHECK: %[[B:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFcommon_equivalenceEb") fortran_attrs<volatile> : (!fir.ptr<f32, volatile>, !fir.ref<!fir.array<4xi8>>, !fir.dscope) -> (!fir.ptr<f32, volatile>, !fir.ptr<f32, volatile>)
! CHECK: hlfir.assign %{{.*}} to %[[B]]#0 : f32, !fir.ptr<f32, volatile>

! CHECK-LABEL: func.func @_QPnon_volatile_equivalence()
subroutine non_volatile_equivalence()
  real :: a, b
  equivalence (a, b)
  b = 1.0
end subroutine
! CHECK-NOT: fir.volatile_cast
! CHECK: %[[B:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFnon_volatile_equivalenceEb") : (!fir.ptr<f32>, !fir.ref<!fir.array<4xi8>>, !fir.dscope) -> (!fir.ptr<f32>, !fir.ptr<f32>)
! CHECK: hlfir.assign %{{.*}} to %[[B]]#0 : f32, !fir.ptr<f32>

! CHECK-LABEL: func.func @_QPnon_volatile_pointer(
subroutine non_volatile_pointer(p)
  real, pointer :: p
  p = 1.0
end subroutine
! CHECK-NOT: fir.volatile_cast
! CHECK: %[[P:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFnon_volatile_pointerEp") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<f32>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.ptr<f32>>>, !fir.ref<!fir.box<!fir.ptr<f32>>>)
! CHECK: %[[LOAD:.*]] = fir.load %[[P]]#0 : !fir.ref<!fir.box<!fir.ptr<f32>>>
! CHECK: %[[ADDR:.*]] = fir.box_addr %[[LOAD]] : (!fir.box<!fir.ptr<f32>>) -> !fir.ptr<f32>
! CHECK: hlfir.assign %{{.*}} to %[[ADDR]] : f32, !fir.ptr<f32>
