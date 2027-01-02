// Test that the loops generated for hlfir.assign inside an OpenACC kernels
// construct are acc.loop operations with the independent clause.

// RUN: fir-opt --inline-hlfir-assign --inline-hlfir-allocatable-expr-assign %s | FileCheck %s

// Fortran source code:
//  subroutine kernels_pointers(pa, pb)
//    real, pointer :: pa(:), pb(:)
//    !$acc kernels
//    pb = pa
//    !$acc end kernels
//  end subroutine
//
//  subroutine kernels_2d(a, b, n, m)
//    integer :: n, m
//    real :: a(n, m), b(n, m)
//    !$acc kernels
//    a = b
//    !$acc end kernels
//  end subroutine
//
//  subroutine kernels_alloc(a, b)
//    real, allocatable :: a(:)
//    real :: b(:)
//    !$acc kernels
//    a = b + 1.0
//    !$acc end kernels
//  end subroutine
//
//  subroutine parallel_pointers(pa, pb)
//    real, pointer :: pa(:), pb(:)
//    !$acc parallel
//    pb = pa
//    !$acc end parallel
//  end subroutine

// The pointers may overlap: all the loops on both sides of the run-time
// overlap check are independent.
// CHECK-LABEL: func.func @_QPkernels_pointers(
// CHECK:         acc.kernels {
// CHECK:           fir.if %{{.*}} {
// CHECK:             acc.loop control(%{{.*}} : index) = (%[[C1:.*]] : index) to (%{{.*}} : index) step (%[[C1]] : index) {
// CHECK:               hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>
// CHECK:               acc.yield
// CHECK:             } inclusiveUpperbound(array<i1: true>) independent
// CHECK:           } else {
// CHECK:             fir.allocmem !fir.array<?xf32>
// CHECK:             acc.loop control(%{{.*}} : index) = (%[[C1]] : index) to (%{{.*}} : index) step (%[[C1]] : index) {
// CHECK:               hlfir.assign %{{.*}} to %{{.*}} temporary_lhs : f32, !fir.ref<f32>
// CHECK:               acc.yield
// CHECK:             } inclusiveUpperbound(array<i1: true>) independent
// CHECK:             acc.loop control(%{{.*}} : index) = (%[[C1]] : index) to (%{{.*}} : index) step (%[[C1]] : index) {
// CHECK:               hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>
// CHECK:               acc.yield
// CHECK:             } inclusiveUpperbound(array<i1: true>) independent
// CHECK:             fir.freemem
// CHECK:           }
// CHECK:           acc.terminator
func.func @_QPkernels_pointers(%arg0: !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>> {fir.bindc_name = "pa"}, %arg1: !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>> {fir.bindc_name = "pb"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFkernels_pointersEpa") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>)
  %2:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFkernels_pointersEpb") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>)
  acc.kernels {
    %3 = fir.load %1#0 : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>
    %4 = fir.load %2#0 : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>
    hlfir.assign %3 to %4 : !fir.box<!fir.ptr<!fir.array<?xf32>>>, !fir.box<!fir.ptr<!fir.array<?xf32>>>
    acc.terminator
  }
  return
}

// A single acc.loop collapses the loop nest, with the outer loop first.
// CHECK-LABEL: func.func @_QPkernels_2d(
// CHECK:         %[[SHAPE:.*]] = fir.shape %[[N:.*]], %[[M:.*]] : (index, index) -> !fir.shape<2>
// CHECK:         %[[A:.*]]:2 = hlfir.declare %{{.*}}(%[[SHAPE]]) {{.*}}uniq_name("_QFkernels_2dEa")
// CHECK:         %[[B:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFkernels_2dEb")
// CHECK:         acc.kernels {
// CHECK:           acc.loop control(%[[J:.*]] : index, %[[I:.*]] : index) = (%[[C1:.*]], %[[C1]] : index, index) to (%[[M]], %[[N]] : index, index) step (%[[C1]], %[[C1]] : index, index) {
// CHECK:             %[[RHS:.*]] = hlfir.designate %[[B]]#0 (%[[I]], %[[J]])
// CHECK:             %[[VAL:.*]] = fir.load %[[RHS]] : !fir.ref<f32>
// CHECK:             %[[LHS:.*]] = hlfir.designate %[[A]]#0 (%[[I]], %[[J]])
// CHECK:             hlfir.assign %[[VAL]] to %[[LHS]] : f32, !fir.ref<f32>
// CHECK:             acc.yield
// CHECK:           } inclusiveUpperbound(array<i1: true, true>) collapse([2]) collapseDeviceType([#acc.device_type<none>]) independent
// CHECK:           acc.terminator
func.func @_QPkernels_2d(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "a"}, %arg1: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "b"}, %arg2: !fir.ref<i32> {fir.bindc_name = "n"}, %arg3: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFkernels_2dEn") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %2:2 = hlfir.declare %arg3 dummy_scope %0 arg 4 uniq_name("_QFkernels_2dEm") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
  %3 = fir.load %1#0 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> i64
  %5 = fir.convert %4 : (i64) -> index
  %c0 = arith.constant 0 : index
  %6 = arith.cmpi sgt, %5, %c0 : index
  %7 = arith.select %6, %5, %c0 : index
  %8 = fir.load %2#0 : !fir.ref<i32>
  %9 = fir.convert %8 : (i32) -> i64
  %10 = fir.convert %9 : (i64) -> index
  %c0_0 = arith.constant 0 : index
  %11 = arith.cmpi sgt, %10, %c0_0 : index
  %12 = arith.select %11, %10, %c0_0 : index
  %13 = fir.shape %7, %12 : (index, index) -> !fir.shape<2>
  %14:2 = hlfir.declare %arg0(%13) dummy_scope %0 arg 1 uniq_name("_QFkernels_2dEa") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.dscope) -> (!fir.box<!fir.array<?x?xf32>>, !fir.ref<!fir.array<?x?xf32>>)
  %15 = fir.load %1#0 : !fir.ref<i32>
  %16 = fir.convert %15 : (i32) -> i64
  %17 = fir.convert %16 : (i64) -> index
  %c0_1 = arith.constant 0 : index
  %18 = arith.cmpi sgt, %17, %c0_1 : index
  %19 = arith.select %18, %17, %c0_1 : index
  %20 = fir.load %2#0 : !fir.ref<i32>
  %21 = fir.convert %20 : (i32) -> i64
  %22 = fir.convert %21 : (i64) -> index
  %c0_2 = arith.constant 0 : index
  %23 = arith.cmpi sgt, %22, %c0_2 : index
  %24 = arith.select %23, %22, %c0_2 : index
  %25 = fir.shape %19, %24 : (index, index) -> !fir.shape<2>
  %26:2 = hlfir.declare %arg1(%25) dummy_scope %0 arg 2 uniq_name("_QFkernels_2dEb") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.dscope) -> (!fir.box<!fir.array<?x?xf32>>, !fir.ref<!fir.array<?x?xf32>>)
  acc.kernels {
    hlfir.assign %26#0 to %14#0 : !fir.box<!fir.array<?x?xf32>>, !fir.box<!fir.array<?x?xf32>>
    acc.terminator
  }
  return
}

// Each branch of the reallocation has its own loop.
// CHECK-LABEL: func.func @_QPkernels_alloc(
// CHECK:         acc.kernels {
// CHECK:           fir.if %{{.*}} -> (i1, !fir.heap<!fir.array<?xf32>>) {
// CHECK:             fir.if %{{.*}} -> (!fir.heap<!fir.array<?xf32>>) {
// CHECK:               acc.loop control(%{{.*}} : index) = {{.*}} {
// CHECK:                 hlfir.apply
// CHECK:                 hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>
// CHECK:                 acc.yield
// CHECK:               } inclusiveUpperbound(array<i1: true>) independent
// CHECK:             } else {
// CHECK:               acc.loop control(%{{.*}} : index) = {{.*}} {
// CHECK:                 hlfir.apply
// CHECK:                 hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>
// CHECK:                 acc.yield
// CHECK:               } inclusiveUpperbound(array<i1: true>) independent
// CHECK:             }
// CHECK:           } else {
// CHECK:             acc.loop control(%{{.*}} : index) = {{.*}} {
// CHECK:               hlfir.apply
// CHECK:               hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>
// CHECK:               acc.yield
// CHECK:             } inclusiveUpperbound(array<i1: true>) independent
// CHECK:           }
// CHECK:           acc.terminator
func.func @_QPkernels_alloc(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>> {fir.bindc_name = "a"}, %arg1: !fir.box<!fir.array<?xf32>> {fir.bindc_name = "b"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFkernels_allocEa") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>, !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>)
  %2:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFkernels_allocEb") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> (!fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>)
  acc.kernels {
    %cst = arith.constant 1.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %3:3 = fir.box_dims %2#0, %c0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
    %4 = fir.shape %3#1 : (index) -> !fir.shape<1>
    %5 = hlfir.elemental %4 unordered : (!fir.shape<1>) -> !hlfir.expr<?xf32> {
    ^bb0(%arg2: index):
      %6 = hlfir.designate %2#0 (%arg2)  : (!fir.box<!fir.array<?xf32>>, index) -> !fir.ref<f32>
      %7 = fir.load %6 : !fir.ref<f32>
      %8 = arith.addf %7, %cst fastmath<contract> : f32
      hlfir.yield_element %8 : f32
    }
    hlfir.assign %5 to %1#0 realloc : !hlfir.expr<?xf32>, !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
    hlfir.destroy %5 : !hlfir.expr<?xf32>
    acc.terminator
  }
  return
}

// In a parallel construct, the assignment runs redundantly in every gang:
// no acc.loop is generated.
// CHECK-LABEL: func.func @_QPparallel_pointers(
// CHECK:         acc.parallel {
// CHECK-NOT:       acc.loop
// CHECK:           fir.do_loop
// CHECK-NOT:       acc.loop
// CHECK:           fir.do_loop
// CHECK-NOT:       acc.loop
// CHECK:           fir.do_loop
// CHECK-NOT:       acc.loop
// CHECK:           acc.yield
func.func @_QPparallel_pointers(%arg0: !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>> {fir.bindc_name = "pa"}, %arg1: !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>> {fir.bindc_name = "pb"}) {
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFparallel_pointersEpa") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>)
  %2:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFparallel_pointersEpb") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.dscope) -> (!fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>, !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>)
  acc.parallel {
    %3 = fir.load %1#0 : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>
    %4 = fir.load %2#0 : !fir.ref<!fir.box<!fir.ptr<!fir.array<?xf32>>>>
    hlfir.assign %3 to %4 : !fir.box<!fir.ptr<!fir.array<?xf32>>>, !fir.box<!fir.ptr<!fir.array<?xf32>>>
    acc.yield
  }
  return
}
