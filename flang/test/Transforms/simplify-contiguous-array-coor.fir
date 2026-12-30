// Test the rewrite of box-based fir.array_coor into
//   fir.array_coor (fir.box_addr %box)(fir.shape <box extents>) %indices...
// when %box is provably contiguous. In an OpenACC compute construct, the box
// of a data clause variable is the result of a data entry operation, and the
// proof must look through that operation to the definition outside the
// construct.
// RUN: fir-opt --simplify-contiguous-array-coor %s | FileCheck %s

// subroutine test_host(q, n)
//   integer :: n
//   real :: q(n, n, 2)
//   associate (u => q(:, :, 2))
//     u(1, 2) = 1.0
//   end associate
// end subroutine
func.func @_QPtest_host(%arg0: !fir.ref<!fir.array<?x?x2xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %cst = arith.constant 1.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_hostEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %4, %4, %c2 : (index, index, index) -> !fir.shape<3>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_hostEq") : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<?x?x2xf32>>
  %7 = fir.embox %6(%5) : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>) -> !fir.box<!fir.array<?x?x2xf32>>
  %8 = arith.maxsi %4, %c0 : index
  %9 = fir.shape %8, %8 : (index, index) -> !fir.shape<2>
  %10 = fir.undefined index
  %11 = fir.slice %c1, %4, %c1, %c1, %4, %c1, %c2, %10, %10 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %12 = fir.embox %6(%5) [%11] : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.declare %12 uniq_name("_QFtest_hostEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = fir.array_coor %14 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
  fir.store %cst to %15 : !fir.ref<f32>
  return
}
// CHECK-LABEL: func.func @_QPtest_host(
// CHECK:         %[[BOX:.*]] = fir.rebox %{{.*}} : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
// CHECK-DAG:     %[[ADDR:.*]] = fir.box_addr %[[BOX]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.ref<!fir.array<?x?xf32>>
// CHECK-DAG:     %[[DIMS0:.*]]:3 = fir.box_dims %[[BOX]], %c0{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:     %[[DIMS1:.*]]:3 = fir.box_dims %[[BOX]], %c1{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:     %[[SHAPE:.*]] = fir.shape %[[DIMS0]]#1, %[[DIMS1]]#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:     %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) %c1, %c2 : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, index, index) -> !fir.ref<f32>
// CHECK:         fir.store %{{.*}} to %[[COOR]] : !fir.ref<f32>

// A box-based access with a fir.shape operand has lower bounds of one.
// Canonicalization creates such accesses when it pulls a rank-reducing
// fir.rebox into an access through fir.box_addr.
func.func @_QPtest_shape(%arg0: !fir.ref<!fir.array<?x3xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c3 = arith.constant 3 : index
  %cst = arith.constant 1.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_shapeEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %4, %c3 : (index, index) -> !fir.shape<2>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_shapeEq") : (!fir.ref<!fir.array<?x3xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<?x3xf32>>
  %7 = fir.undefined index
  %8 = fir.slice %c1, %4, %c1, %c2, %7, %7 : (index, index, index, index, index, index) -> !fir.slice<2>
  %9 = fir.embox %6(%5) [%8] : (!fir.ref<!fir.array<?x3xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<?xf32>>
  %10 = fir.declare %9 uniq_name("_QFtest_shapeEu") fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %11 = fir.rebox %10 : (!fir.box<!fir.array<?xf32>>) -> !fir.box<!fir.array<?xf32>>
  %12 = fir.convert %2 : (i32) -> i64
  %13:3 = fir.box_dims %11, %c0 : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
  %14 = fir.shape %13#1 : (index) -> !fir.shape<1>
  %15 = fir.array_coor %10(%14) %12 : (!fir.box<!fir.array<?xf32>>, !fir.shape<1>, i64) -> !fir.ref<f32>
  fir.store %cst to %15 : !fir.ref<f32>
  return
}
// CHECK-LABEL: func.func @_QPtest_shape(
// CHECK:         %[[U:.*]] = fir.declare %{{.*}} uniq_name("_QFtest_shapeEu") fortran_attrs<contiguous>
// CHECK:         %[[IDX:.*]] = fir.convert %{{.*}} : (i32) -> i64
// CHECK-DAG:     %[[ADDR:.*]] = fir.box_addr %[[U]] : (!fir.box<!fir.array<?xf32>>) -> !fir.ref<!fir.array<?xf32>>
// CHECK-DAG:     %[[DIMS:.*]]:3 = fir.box_dims %[[U]], %c0{{.*}} : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
// CHECK-DAG:     %[[SHAPE:.*]] = fir.shape %[[DIMS]]#1 : (index) -> !fir.shape<1>
// CHECK-DAG:     %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) %[[IDX]] : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, i64) -> !fir.ref<f32>
// CHECK:         fir.store %{{.*}} to %[[COOR]] : !fir.ref<f32>

// The lower bounds of the access come from its fir.shift operand.
// FIR was generated using -inline-all option.
// module m
// contains
//   subroutine inner(x)
//     real :: x(0:, :)
//     x(1, 2) = 1.0
//   end subroutine
// end module
// subroutine test_inlined_shift(q, n)
//   use m
//   integer :: n
//   real :: q(n, n)
//   call inner(q)
// end subroutine
func.func @_QPtest_inlined_shift(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %cst = arith.constant 1.000000e+00 : f32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_inlined_shiftEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %4, %4 : (index, index) -> !fir.shape<2>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_inlined_shiftEq") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<?x?xf32>>
  %7 = fir.embox %6(%5) : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>) -> !fir.box<!fir.array<?x?xf32>>
  %8 = fir.dummy_scope : !fir.dscope
  %9 = fir.shift %c0, %c1 : (index, index) -> !fir.shift<2>
  %10 = fir.declare %7(%9) dummy_scope %8 arg 1 uniq_name("_QMmFinnerEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.shift<2>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %11 = fir.array_coor %10(%9) %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, !fir.shift<2>, index, index) -> !fir.ref<f32>
  fir.store %cst to %11 : !fir.ref<f32>
  return
}
// CHECK-LABEL: func.func @_QPtest_inlined_shift(
// CHECK:         %[[X:.*]] = fir.declare %{{.*}}(%{{.*}}) dummy_scope %{{.*}} arg 1 uniq_name("_QMmFinnerEx")
// CHECK-DAG:     %[[ADDR:.*]] = fir.box_addr %[[X]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.ref<!fir.array<?x?xf32>>
// CHECK-DAG:     %[[DIMS0:.*]]:3 = fir.box_dims %[[X]], %c0{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:     %[[DIMS1:.*]]:3 = fir.box_dims %[[X]], %c1{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:     %[[SHAPE:.*]] = fir.shape_shift %c0, %[[DIMS0]]#1, %c1, %[[DIMS1]]#1 : (index, index, index, index) -> !fir.shapeshift<2>
// CHECK-DAG:     %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) %c1, %c2 : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>, index, index) -> !fir.ref<f32>
// CHECK:         fir.store %{{.*}} to %[[COOR]] : !fir.ref<f32>

// subroutine test_present(q, n)
//   integer :: n
//   real :: q(n, n, 2)
//   associate (u => q(:, :, 2))
//     !$acc serial present(u)
//     u(1, 2) = 1.0
//     !$acc end serial
//   end associate
// end subroutine
func.func @_QPtest_present(%arg0: !fir.ref<!fir.array<?x?x2xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %cst = arith.constant 1.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_presentEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %4, %4, %c2 : (index, index, index) -> !fir.shape<3>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_presentEq") : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<?x?x2xf32>>
  %7 = fir.embox %6(%5) : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>) -> !fir.box<!fir.array<?x?x2xf32>>
  %8 = arith.maxsi %4, %c0 : index
  %9 = fir.shape %8, %8 : (index, index) -> !fir.shape<2>
  %10 = fir.undefined index
  %11 = fir.slice %c1, %4, %c1, %c1, %4, %c1, %c2, %10, %10 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %12 = fir.embox %6(%5) [%11] : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.declare %12 uniq_name("_QFtest_presentEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = acc.present var(%14 : !fir.box<!fir.array<?x?xf32>>) name("u") -> !fir.box<!fir.array<?x?xf32>>
  acc.serial dataOperands(%15 : !fir.box<!fir.array<?x?xf32>>) {
    %16 = fir.declare %15 uniq_name("_QFtest_presentEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
    %17 = fir.array_coor %16 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
    fir.store %cst to %17 : !fir.ref<f32>
    acc.yield
  }
  acc.delete accVar(%15 : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_present) name("u")
  return
}
// CHECK-LABEL: func.func @_QPtest_present(
// CHECK:         %[[PRESENT:.*]] = acc.present var(%{{.*}} : !fir.box<!fir.array<?x?xf32>>) name("u")
// CHECK:         acc.serial dataOperands(%[[PRESENT]] : !fir.box<!fir.array<?x?xf32>>) {
// CHECK:           %[[U:.*]] = fir.declare %[[PRESENT]] uniq_name("_QFtest_presentEu")
// CHECK-DAG:       %[[ADDR:.*]] = fir.box_addr %[[U]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.ref<!fir.array<?x?xf32>>
// CHECK-DAG:       %[[DIMS0:.*]]:3 = fir.box_dims %[[U]], %c0{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[DIMS1:.*]]:3 = fir.box_dims %[[U]], %c1{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[SHAPE:.*]] = fir.shape %[[DIMS0]]#1, %[[DIMS1]]#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:       %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) %c1, %c2 : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, index, index) -> !fir.ref<f32>
// CHECK:           fir.store %{{.*}} to %[[COOR]] : !fir.ref<f32>
// CHECK:           acc.yield

// The slice operand is kept, and the constant extent comes from the type.
// The new operations are created inside the loop, right before the access.
// subroutine test_slice(q, n)
//   integer :: n
//   real :: q(10, n, 2)
//   associate (u => q(:, :, 2))
//     !$acc serial present(u)
//     u(1:10:2, 2) = 1.0
//     !$acc end serial
//   end associate
// end subroutine
func.func @_QPtest_slice(%arg0: !fir.ref<!fir.array<10x?x2xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c5 = arith.constant 5 : index
  %cst = arith.constant 1.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %c10 = arith.constant 10 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_sliceEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %c10, %4, %c2 : (index, index, index) -> !fir.shape<3>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_sliceEq") : (!fir.ref<!fir.array<10x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<10x?x2xf32>>
  %7 = fir.undefined index
  %8 = fir.slice %c1, %c10, %c1, %c1, %4, %c1, %c2, %7, %7 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %9 = fir.embox %6(%5) [%8] : (!fir.ref<!fir.array<10x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<10x?xf32>>
  %10 = fir.declare %9 uniq_name("_QFtest_sliceEu") : (!fir.box<!fir.array<10x?xf32>>) -> !fir.box<!fir.array<10x?xf32>>
  %11 = fir.rebox %10 : (!fir.box<!fir.array<10x?xf32>>) -> !fir.box<!fir.array<10x?xf32>>
  %12 = acc.present var(%11 : !fir.box<!fir.array<10x?xf32>>) name("u") -> !fir.box<!fir.array<10x?xf32>>
  acc.serial dataOperands(%12 : !fir.box<!fir.array<10x?xf32>>) {
    %13 = fir.declare %12 uniq_name("_QFtest_sliceEu") : (!fir.box<!fir.array<10x?xf32>>) -> !fir.box<!fir.array<10x?xf32>>
    %14 = fir.undefined index
    %15 = fir.slice %c1, %c10, %c2, %c2, %14, %14 : (index, index, index, index, index, index) -> !fir.slice<2>
    fir.do_loop %arg2 = %c1 to %c5 step %c1 unordered {
      %16:3 = fir.box_dims %13, %c0 : (!fir.box<!fir.array<10x?xf32>>, index) -> (index, index, index)
      %17:3 = fir.box_dims %13, %c1 : (!fir.box<!fir.array<10x?xf32>>, index) -> (index, index, index)
      %18 = fir.shape %16#1, %17#1 : (index, index) -> !fir.shape<2>
      %19 = fir.array_coor %13(%18) [%15] %arg2, %c2 : (!fir.box<!fir.array<10x?xf32>>, !fir.shape<2>, !fir.slice<2>, index, index) -> !fir.ref<f32>
      fir.store %cst to %19 : !fir.ref<f32>
    }
    acc.yield
  }
  acc.delete accVar(%12 : !fir.box<!fir.array<10x?xf32>>) dataClause(acc_present) name("u")
  return
}
// CHECK-LABEL: func.func @_QPtest_slice(
// CHECK:         acc.serial
// CHECK:           %[[U:.*]] = fir.declare %{{.*}} uniq_name("_QFtest_sliceEu")
// CHECK:           %[[SLICE:.*]] = fir.slice %c1, %c10, %c2, %c2, %{{.*}}, %{{.*}} : (index, index, index, index, index, index) -> !fir.slice<2>
// CHECK:           fir.do_loop %[[I:.*]] = %c1 to %c5 step %c1 unordered {
// CHECK:             fir.shape %{{.*}}#1, %{{.*}}#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:         %[[C10:.*]] = arith.constant 10 : index
// CHECK-DAG:         %[[DIMS1:.*]]:3 = fir.box_dims %[[U]], %{{.*}} : (!fir.box<!fir.array<10x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:         %[[SHAPE:.*]] = fir.shape %[[C10]], %[[DIMS1]]#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:         %[[ADDR:.*]] = fir.box_addr %[[U]] : (!fir.box<!fir.array<10x?xf32>>) -> !fir.ref<!fir.array<10x?xf32>>
// CHECK-DAG:         %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) [%[[SLICE]]] %[[I]], %c2 : (!fir.ref<!fir.array<10x?xf32>>, !fir.shape<2>, !fir.slice<2>, index, index) -> !fir.ref<f32>
// CHECK:             fir.store %{{.*}} to %[[COOR]] : !fir.ref<f32>

// subroutine test_copy(q, n)
//   integer :: n
//   real :: q(n, n, 2)
//   associate (u => q(:, :, 1), v => q(:, :, 2))
//     !$acc kernels copyin(u) copyout(v)
//     v(1, 2) = u(2, 1)
//     !$acc end kernels
//   end associate
// end subroutine
func.func @_QPtest_copy(%arg0: !fir.ref<!fir.array<?x?x2xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_copyEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %4, %4, %c2 : (index, index, index) -> !fir.shape<3>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_copyEq") : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<?x?x2xf32>>
  %7 = fir.embox %6(%5) : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>) -> !fir.box<!fir.array<?x?x2xf32>>
  %8 = arith.maxsi %4, %c0 : index
  %9 = fir.shape %8, %8 : (index, index) -> !fir.shape<2>
  %10 = fir.undefined index
  %11 = fir.slice %c1, %4, %c1, %c1, %4, %c1, %c1, %10, %10 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %12 = fir.embox %6(%5) [%11] : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.declare %12 uniq_name("_QFtest_copyEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = fir.undefined index
  %16 = fir.slice %c1, %4, %c1, %c1, %4, %c1, %c2, %15, %15 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %17 = fir.embox %6(%5) [%16] : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>>
  %18 = fir.declare %17 uniq_name("_QFtest_copyEv") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %19 = fir.rebox %18 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %20 = acc.copyin var(%14 : !fir.box<!fir.array<?x?xf32>>) name("u") -> !fir.box<!fir.array<?x?xf32>>
  %21 = acc.create var(%19 : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_copyout) name("v") -> !fir.box<!fir.array<?x?xf32>>
  acc.kernels dataOperands(%20, %21 : !fir.box<!fir.array<?x?xf32>>, !fir.box<!fir.array<?x?xf32>>) {
    %22 = fir.declare %20 uniq_name("_QFtest_copyEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
    %23 = fir.declare %21 uniq_name("_QFtest_copyEv") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
    %24 = fir.array_coor %22 %c2, %c1 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
    %25 = fir.load %24 : !fir.ref<f32>
    %26 = fir.array_coor %23 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
    fir.store %25 to %26 : !fir.ref<f32>
    acc.terminator
  }
  acc.delete accVar(%20 : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_copyin) name("u")
  acc.copyout accVar(%21 : !fir.box<!fir.array<?x?xf32>>) to var(%19 : !fir.box<!fir.array<?x?xf32>>) name("v")
  return
}
// CHECK-LABEL: func.func @_QPtest_copy(
// CHECK:         %[[COPYIN:.*]] = acc.copyin var(%{{.*}} : !fir.box<!fir.array<?x?xf32>>) name("u")
// CHECK:         %[[CREATE:.*]] = acc.create var(%{{.*}} : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_copyout) name("v")
// CHECK:         acc.kernels dataOperands(%[[COPYIN]], %[[CREATE]] : !fir.box<!fir.array<?x?xf32>>, !fir.box<!fir.array<?x?xf32>>) {
// CHECK:           %[[U:.*]] = fir.declare %[[COPYIN]] uniq_name("_QFtest_copyEu")
// CHECK:           %[[V:.*]] = fir.declare %[[CREATE]] uniq_name("_QFtest_copyEv")
// CHECK-DAG:       %[[UADDR:.*]] = fir.box_addr %[[U]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.ref<!fir.array<?x?xf32>>
// CHECK-DAG:       %[[UDIMS0:.*]]:3 = fir.box_dims %[[U]], %c0{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[UDIMS1:.*]]:3 = fir.box_dims %[[U]], %c1{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[USHAPE:.*]] = fir.shape %[[UDIMS0]]#1, %[[UDIMS1]]#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:       %[[UCOOR:.*]] = fir.array_coor %[[UADDR]](%[[USHAPE]]) %c2, %c1 : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, index, index) -> !fir.ref<f32>
// CHECK-DAG:       %[[LOAD:.*]] = fir.load %[[UCOOR]] : !fir.ref<f32>
// CHECK-DAG:       %[[VADDR:.*]] = fir.box_addr %[[V]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.ref<!fir.array<?x?xf32>>
// CHECK-DAG:       %[[VDIMS0:.*]]:3 = fir.box_dims %[[V]], %c0{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[VDIMS1:.*]]:3 = fir.box_dims %[[V]], %c1{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[VSHAPE:.*]] = fir.shape %[[VDIMS0]]#1, %[[VDIMS1]]#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:       %[[VCOOR:.*]] = fir.array_coor %[[VADDR]](%[[VSHAPE]]) %c1, %c2 : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, index, index) -> !fir.ref<f32>
// CHECK:           fir.store %[[LOAD]] to %[[VCOOR]] : !fir.ref<f32>
// CHECK:           acc.terminator

// The private copy of a contiguous variable is contiguous.
// subroutine test_private(q, n)
//   integer :: n
//   real :: q(n, n, 2)
//   associate (u => q(:, :, 2))
//     !$acc serial private(u)
//     u(1, 2) = 1.0
//     !$acc end serial
//   end associate
// end subroutine
acc.private.recipe @privatization_box_UxUxf32 : !fir.box<!fir.array<?x?xf32>> init {
^bb0(%arg0: !fir.box<!fir.array<?x?xf32>>):
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0:3 = fir.box_dims %arg0, %c0 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
  %1:3 = fir.box_dims %arg0, %c1 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
  %2 = fir.allocmem !fir.array<?x?xf32>, %0#1, %1#1 <{bindc_name = "acc.private.init", uniq_name = ""}> {acc.var_name = #acc.var_name<"<acc.varname.placeholder>">}
  %3 = fir.shape_shift %0#0, %0#1, %1#0, %1#1 : (index, index, index, index) -> !fir.shapeshift<2>
  %4 = fir.embox %2(%3) : (!fir.heap<!fir.array<?x?xf32>>, !fir.shapeshift<2>) -> !fir.box<!fir.array<?x?xf32>>
  acc.yield %4 : !fir.box<!fir.array<?x?xf32>>
} destroy {
^bb0(%arg0: !fir.box<!fir.array<?x?xf32>>, %arg1: !fir.box<!fir.array<?x?xf32>>):
  %0 = fir.box_addr %arg1 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.ref<!fir.array<?x?xf32>>
  %1 = fir.convert %0 : (!fir.ref<!fir.array<?x?xf32>>) -> !fir.heap<!fir.array<?x?xf32>>
  fir.freemem %1 : !fir.heap<!fir.array<?x?xf32>>
  acc.terminator
}
func.func @_QPtest_private(%arg0: !fir.ref<!fir.array<?x?x2xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %cst = arith.constant 1.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_privateEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %4, %4, %c2 : (index, index, index) -> !fir.shape<3>
  %6 = fir.declare %arg0(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_privateEq") : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<?x?x2xf32>>
  %7 = fir.embox %6(%5) : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>) -> !fir.box<!fir.array<?x?x2xf32>>
  %8 = arith.maxsi %4, %c0 : index
  %9 = fir.shape %8, %8 : (index, index) -> !fir.shape<2>
  %10 = fir.undefined index
  %11 = fir.slice %c1, %4, %c1, %c1, %4, %c1, %c2, %10, %10 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %12 = fir.embox %6(%5) [%11] : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.declare %12 uniq_name("_QFtest_privateEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %14 = fir.rebox %13 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %15 = acc.private var(%14 : !fir.box<!fir.array<?x?xf32>>) recipe(@privatization_box_UxUxf32) name("u") -> !fir.box<!fir.array<?x?xf32>>
  acc.serial private(%15 : !fir.box<!fir.array<?x?xf32>>) {
    %16 = fir.declare %15 uniq_name("_QFtest_privateEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
    %17 = fir.array_coor %16 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
    fir.store %cst to %17 : !fir.ref<f32>
    acc.yield
  }
  return
}
// CHECK-LABEL: func.func @_QPtest_private(
// CHECK:         %[[PRIVATE:.*]] = acc.private var(%{{.*}} : !fir.box<!fir.array<?x?xf32>>) recipe(@privatization_box_UxUxf32) name("u")
// CHECK:         acc.serial private(%[[PRIVATE]] : !fir.box<!fir.array<?x?xf32>>) {
// CHECK:           %[[U:.*]] = fir.declare %[[PRIVATE]] uniq_name("_QFtest_privateEu")
// CHECK-DAG:       %[[ADDR:.*]] = fir.box_addr %[[U]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.ref<!fir.array<?x?xf32>>
// CHECK-DAG:       %[[DIMS0:.*]]:3 = fir.box_dims %[[U]], %c0{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[DIMS1:.*]]:3 = fir.box_dims %[[U]], %c1{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// CHECK-DAG:       %[[SHAPE:.*]] = fir.shape %[[DIMS0]]#1, %[[DIMS1]]#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:       %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) %c1, %c2 : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, index, index) -> !fir.ref<f32>
// CHECK:           fir.store %{{.*}} to %[[COOR]] : !fir.ref<f32>
// CHECK:           acc.yield

// The accesses through acc.cache are not rewritten, even for a contiguous
// variable: the layout of the cached data is up to the implementation.
// subroutine test_cache(q, v, n)
//   integer :: n, i
//   real :: q(n, n, 2), v(n)
//   associate (u => q(:, :, 2))
//     !$acc parallel loop present(u, v)
//     do i = 2, n - 1
//       !$acc cache(u(i-1:i+1, 1))
//       v(i) = u(i-1, 1) + u(i+1, 1)
//     end do
//   end associate
// end subroutine
acc.private.recipe @privatization_ref_i32 : !fir.ref<i32> init {
^bb0(%arg0: !fir.ref<i32>):
  %0 = fir.alloca i32 <{bindc_name = "acc.private.init"}> {acc.var_name = #acc.var_name<"<acc.varname.placeholder>">}
  acc.yield %0 : !fir.ref<i32>
}
func.func @_QPtest_cache(%arg0: !fir.ref<!fir.array<?x?x2xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<!fir.array<?xf32>> {fir.bindc_name = "v"}, %arg2: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFtest_cacheEi"}>
  %2 = fir.declare %1 uniq_name("_QFtest_cacheEi") : (!fir.ref<i32>) -> !fir.ref<i32>
  %3 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_cacheEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.load %3 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> index
  %6 = arith.maxsi %5, %c0 : index
  %7 = fir.shape %6, %6, %c2 : (index, index, index) -> !fir.shape<3>
  %8 = fir.declare %arg0(%7) dummy_scope %0 arg 1 uniq_name("_QFtest_cacheEq") : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<?x?x2xf32>>
  %9 = fir.embox %8(%7) : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>) -> !fir.box<!fir.array<?x?x2xf32>>
  %10 = fir.shape %6 : (index) -> !fir.shape<1>
  %11 = fir.declare %arg1(%10) dummy_scope %0 arg 2 uniq_name("_QFtest_cacheEv") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
  %12 = fir.embox %11(%10) : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
  %13 = arith.maxsi %6, %c0 : index
  %14 = fir.shape %13, %13 : (index, index) -> !fir.shape<2>
  %15 = fir.undefined index
  %16 = fir.slice %c1, %6, %c1, %c1, %6, %c1, %c2, %15, %15 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %17 = fir.embox %8(%7) [%16] : (!fir.ref<!fir.array<?x?x2xf32>>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>>
  %18 = fir.declare %17 uniq_name("_QFtest_cacheEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %19 = fir.rebox %18 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %20 = acc.present var(%19 : !fir.box<!fir.array<?x?xf32>>) name("u") -> !fir.box<!fir.array<?x?xf32>>
  %21 = acc.present var(%12 : !fir.box<!fir.array<?xf32>>) name("v") -> !fir.box<!fir.array<?xf32>>
  acc.parallel combined(loop) dataOperands(%20, %21 : !fir.box<!fir.array<?x?xf32>>, !fir.box<!fir.array<?xf32>>) {
    %22 = fir.declare %20 uniq_name("_QFtest_cacheEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
    %23 = fir.box_addr %21 : (!fir.box<!fir.array<?xf32>>) -> !fir.ref<!fir.array<?xf32>>
    %24 = fir.dummy_scope : !fir.dscope
    %25 = fir.declare %23(%10) dummy_scope %24 arg 2 uniq_name("_QFtest_cacheEv") : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<?xf32>>
    %26 = fir.embox %25(%10) : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>) -> !fir.box<!fir.array<?xf32>>
    %27 = fir.load %3 : !fir.ref<i32>
    %28 = arith.subi %27, %c1_i32 : i32
    %29 = acc.private varPtr(%2 : !fir.ref<i32>) recipe(@privatization_ref_i32) implicit(true) name("i") -> !fir.ref<i32>
    acc.loop combined(parallel) private(%29 : !fir.ref<i32>) control(%arg3 : i32) = (%c2_i32 : i32) to (%28 : i32)  step (%c1_i32 : i32) {
      %30 = fir.declare %29 uniq_name("_QFtest_cacheEi") : (!fir.ref<i32>) -> !fir.ref<i32>
      fir.store %arg3 to %30 : !fir.ref<i32>
      %31:3 = fir.box_dims %22, %c0 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
      %32 = fir.load %30 : !fir.ref<i32>
      %33 = arith.subi %32, %c1_i32 : i32
      %34 = fir.convert %33 : (i32) -> index
      %35 = arith.subi %34, %c1 : index
      %36 = arith.addi %32, %c1_i32 : i32
      %37 = fir.convert %36 : (i32) -> index
      %38 = arith.subi %37, %c1 : index
      %39:3 = fir.box_dims %22, %c0 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
      %40 = acc.bounds lowerbound(%35 : index) upperbound(%38 : index) extent(%39#1 : index) stride(%31#2 : index) startIdx(%c1 : index) strideInBytes(true)
      %41:3 = fir.box_dims %22, %c1 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
      %42 = acc.bounds lowerbound(%c0 : index) upperbound(%c0 : index) extent(%c1 : index) stride(%41#2 : index) startIdx(%c1 : index) strideInBytes(true)
      %43 = acc.cache var(%22 : !fir.box<!fir.array<?x?xf32>>) bounds(%40, %42) structured(false) name("u(i-1_4:i+1_4,1)") -> !fir.box<!fir.array<?x?xf32>>
      %44 = fir.declare %43 uniq_name("_QFtest_cacheEu") : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
      %45 = fir.rebox %44 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
      %46 = arith.subi %32, %c1_i32 overflow<nsw> : i32
      %47 = fir.convert %46 : (i32) -> i64
      %48 = fir.array_coor %45 %47, %c1 : (!fir.box<!fir.array<?x?xf32>>, i64, index) -> !fir.ref<f32>
      %49 = fir.load %48 : !fir.ref<f32>
      %50 = arith.addi %32, %c1_i32 overflow<nsw> : i32
      %51 = fir.convert %50 : (i32) -> i64
      %52 = fir.array_coor %45 %51, %c1 : (!fir.box<!fir.array<?x?xf32>>, i64, index) -> !fir.ref<f32>
      %53 = fir.load %52 : !fir.ref<f32>
      %54 = arith.addf %49, %53 fastmath<contract> : f32
      %55 = fir.convert %32 : (i32) -> i64
      %56 = fir.array_coor %25(%10) %55 : (!fir.ref<!fir.array<?xf32>>, !fir.shape<1>, i64) -> !fir.ref<f32>
      fir.store %54 to %56 : !fir.ref<f32>
      acc.yield
    } inclusiveUpperbound(array<i1: true>) independent
    acc.yield
  }
  acc.delete accVar(%20 : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_present) name("u")
  acc.delete accVar(%21 : !fir.box<!fir.array<?xf32>>) dataClause(acc_present) name("v")
  return
}
// CHECK-LABEL: func.func @_QPtest_cache(
// CHECK:             %[[CACHE:.*]] = acc.cache var(%{{.*}} : !fir.box<!fir.array<?x?xf32>>) bounds(%{{.*}}, %{{.*}}) structured(false) name("u(i-1_4:i+1_4,1)")
// CHECK:             %[[U:.*]] = fir.declare %[[CACHE]] uniq_name("_QFtest_cacheEu")
// CHECK:             %[[BOX:.*]] = fir.rebox %[[U]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
// CHECK-NOT:         fir.box_addr
// CHECK:             fir.array_coor %[[BOX]] %{{.*}}, %c1 : (!fir.box<!fir.array<?x?xf32>>, i64, index) -> !fir.ref<f32>
// CHECK-NOT:         fir.box_addr
// CHECK:             fir.array_coor %[[BOX]] %{{.*}}, %c1 : (!fir.box<!fir.array<?x?xf32>>, i64, index) -> !fir.ref<f32>
// CHECK-NOT:         fir.box_addr
// CHECK:             acc.yield

// The length of the CHARACTER elements is a type parameter of the new access.
// subroutine test_char(c, n)
//   integer :: n
//   character(*) :: c(n, 2)
//   associate (u => c(:, 2))
//     !$acc serial present(u)
//     u(1)(1:1) = 'a'
//     !$acc end serial
//   end associate
// end subroutine
func.func @_QPtest_char(%arg0: !fir.boxchar<1> {fir.bindc_name = "c"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_charEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  %3 = fir.convert %2#0 : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<!fir.array<?x2x!fir.char<1,?>>>
  %4 = fir.load %1 : !fir.ref<i32>
  %5 = fir.convert %4 : (i32) -> index
  %6 = arith.maxsi %5, %c0 : index
  %7 = fir.shape %6, %c2 : (index, index) -> !fir.shape<2>
  %8 = fir.declare %3(%7) typeparams %2#1 dummy_scope %0 arg 1 uniq_name("_QFtest_charEc") : (!fir.ref<!fir.array<?x2x!fir.char<1,?>>>, !fir.shape<2>, index, !fir.dscope) -> !fir.ref<!fir.array<?x2x!fir.char<1,?>>>
  %9 = fir.embox %8(%7) typeparams %2#1 : (!fir.ref<!fir.array<?x2x!fir.char<1,?>>>, !fir.shape<2>, index) -> !fir.box<!fir.array<?x2x!fir.char<1,?>>>
  %10 = arith.maxsi %6, %c0 : index
  %11 = fir.shape %10 : (index) -> !fir.shape<1>
  %12 = fir.undefined index
  %13 = fir.slice %c1, %6, %c1, %c2, %12, %12 : (index, index, index, index, index, index) -> !fir.slice<2>
  %14 = fir.embox %8(%7) [%13] typeparams %2#1 : (!fir.ref<!fir.array<?x2x!fir.char<1,?>>>, !fir.shape<2>, !fir.slice<2>, index) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %15 = fir.declare %14 typeparams %2#1 uniq_name("_QFtest_charEu") fortran_attrs<contiguous> : (!fir.box<!fir.array<?x!fir.char<1,?>>>, index) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %16 = fir.rebox %15 : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %17 = acc.present var(%16 : !fir.box<!fir.array<?x!fir.char<1,?>>>) name("u") -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  acc.serial dataOperands(%17 : !fir.box<!fir.array<?x!fir.char<1,?>>>) {
    %18 = fir.declare %17 typeparams %2#1 uniq_name("_QFtest_charEu") : (!fir.box<!fir.array<?x!fir.char<1,?>>>, index) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
    %19 = fir.address_of(@_QQclX61) : !fir.ref<!fir.char<1>>
    %20 = fir.declare %19 typeparams %c1 uniq_name("_QQclX61") fortran_attrs<parameter> : (!fir.ref<!fir.char<1>>, index) -> !fir.ref<!fir.char<1>>
    %21 = fir.array_coor %18 %c1 : (!fir.box<!fir.array<?x!fir.char<1,?>>>, index) -> !fir.ref<!fir.char<1,?>>
    %c1_0 = arith.constant 1 : index
    %22 = arith.subi %c1, %c1_0 : index
    %23 = fir.convert %21 : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<!fir.array<?x!fir.char<1>>>
    %24 = fir.coordinate_of %23, %22 : (!fir.ref<!fir.array<?x!fir.char<1>>>, index) -> !fir.ref<!fir.char<1>>
    %25 = fir.load %20 : !fir.ref<!fir.char<1>>
    fir.store %25 to %24 : !fir.ref<!fir.char<1>>
    acc.yield
  }
  acc.delete accVar(%17 : !fir.box<!fir.array<?x!fir.char<1,?>>>) dataClause(acc_present) name("u")
  return
}
fir.global linkonce @_QQclX61 constant : !fir.char<1> {
  %0 = fir.string_lit "a"(1) : !fir.char<1>
  fir.has_value %0 : !fir.char<1>
}
// CHECK-LABEL: func.func @_QPtest_char(
// CHECK:         acc.serial
// CHECK:           %[[U:.*]] = fir.declare %{{.*}} typeparams %{{.*}} uniq_name("_QFtest_charEu")
// CHECK-DAG:       %[[ADDR:.*]] = fir.box_addr %[[U]] : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> !fir.ref<!fir.array<?x!fir.char<1,?>>>
// CHECK-DAG:       %[[DIMS:.*]]:3 = fir.box_dims %[[U]], %c0{{.*}} : (!fir.box<!fir.array<?x!fir.char<1,?>>>, index) -> (index, index, index)
// CHECK-DAG:       %[[SHAPE:.*]] = fir.shape %[[DIMS]]#1 : (index) -> !fir.shape<1>
// CHECK-DAG:       %[[LEN:.*]] = fir.box_elesize %[[U]] : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> index
// CHECK-DAG:       %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) %c1 typeparams %[[LEN]] : (!fir.ref<!fir.array<?x!fir.char<1,?>>>, !fir.shape<1>, index, index) -> !fir.ref<!fir.char<1,?>>
// CHECK:           fir.convert %[[COOR]] : (!fir.ref<!fir.char<1,?>>) -> !fir.ref<!fir.array<?x!fir.char<1>>>
// CHECK:           acc.yield

// Codegen accepts the length operand of an access through a reference only if
// the result has a dynamic length. An access with a result of constant length
// to a box with elements of dynamic length is not rewritten.
// This FIR is hand-written.
func.func @test_char_constant_result(%arg0: !fir.box<!fir.array<?x!fir.char<1,?>>>, %arg1: index) -> !fir.ref<!fir.char<1,3>> {
  %0 = fir.declare %arg0 uniq_name("x") fortran_attrs<contiguous> : (!fir.box<!fir.array<?x!fir.char<1,?>>>) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
  %1 = fir.array_coor %0 %arg1 : (!fir.box<!fir.array<?x!fir.char<1,?>>>, index) -> !fir.ref<!fir.char<1,3>>
  return %1 : !fir.ref<!fir.char<1,3>>
}
// CHECK-LABEL: func.func @test_char_constant_result(
// CHECK:         %[[X:.*]] = fir.declare %{{.*}} uniq_name("x") fortran_attrs<contiguous>
// CHECK-NOT:     fir.box_addr
// CHECK:         fir.array_coor %[[X]] %{{.*}} : (!fir.box<!fir.array<?x!fir.char<1,?>>>, index) -> !fir.ref<!fir.char<1,3>>
// CHECK-NOT:     fir.box_addr
// CHECK:         return

// The element accesses of a VOLATILE variable stay volatile.
// subroutine test_volatile(q, n)
//   integer :: n
//   real, volatile :: q(n, n, 2)
//   associate (u => q(:, :, 2))
//     u(1, 2) = 1.0
//   end associate
// end subroutine
func.func @_QPtest_volatile(%arg0: !fir.ref<!fir.array<?x?x2xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %cst = arith.constant 1.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_volatileEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.load %1 : !fir.ref<i32>
  %3 = fir.convert %2 : (i32) -> index
  %4 = arith.maxsi %3, %c0 : index
  %5 = fir.shape %4, %4, %c2 : (index, index, index) -> !fir.shape<3>
  %6 = fir.volatile_cast %arg0 : (!fir.ref<!fir.array<?x?x2xf32>>) -> !fir.ref<!fir.array<?x?x2xf32>, volatile>
  %7 = fir.declare %6(%5) dummy_scope %0 arg 1 uniq_name("_QFtest_volatileEq") fortran_attrs<volatile> : (!fir.ref<!fir.array<?x?x2xf32>, volatile>, !fir.shape<3>, !fir.dscope) -> !fir.ref<!fir.array<?x?x2xf32>, volatile>
  %8 = fir.embox %7(%5) : (!fir.ref<!fir.array<?x?x2xf32>, volatile>, !fir.shape<3>) -> !fir.box<!fir.array<?x?x2xf32>, volatile>
  %9 = arith.maxsi %4, %c0 : index
  %10 = fir.shape %9, %9 : (index, index) -> !fir.shape<2>
  %11 = fir.undefined index
  %12 = fir.slice %c1, %4, %c1, %c1, %4, %c1, %c2, %11, %11 : (index, index, index, index, index, index, index, index, index) -> !fir.slice<3>
  %13 = fir.embox %7(%5) [%12] : (!fir.ref<!fir.array<?x?x2xf32>, volatile>, !fir.shape<3>, !fir.slice<3>) -> !fir.box<!fir.array<?x?xf32>, volatile>
  %14 = fir.declare %13 uniq_name("_QFtest_volatileEu") fortran_attrs<volatile> : (!fir.box<!fir.array<?x?xf32>, volatile>) -> !fir.box<!fir.array<?x?xf32>, volatile>
  %15 = fir.rebox %14 : (!fir.box<!fir.array<?x?xf32>, volatile>) -> !fir.box<!fir.array<?x?xf32>, volatile>
  %16 = fir.array_coor %15 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>, volatile>, index, index) -> !fir.ref<f32, volatile>
  fir.store %cst to %16 : !fir.ref<f32, volatile>
  return
}
// CHECK-LABEL: func.func @_QPtest_volatile(
// CHECK:         %[[BOX:.*]] = fir.rebox %{{.*}} : (!fir.box<!fir.array<?x?xf32>, volatile>) -> !fir.box<!fir.array<?x?xf32>, volatile>
// CHECK-DAG:     %[[ADDR:.*]] = fir.box_addr %[[BOX]] : (!fir.box<!fir.array<?x?xf32>, volatile>) -> !fir.ref<!fir.array<?x?xf32>, volatile>
// CHECK-DAG:     %[[DIMS0:.*]]:3 = fir.box_dims %[[BOX]], %c0{{.*}} : (!fir.box<!fir.array<?x?xf32>, volatile>, index) -> (index, index, index)
// CHECK-DAG:     %[[DIMS1:.*]]:3 = fir.box_dims %[[BOX]], %c1{{.*}} : (!fir.box<!fir.array<?x?xf32>, volatile>, index) -> (index, index, index)
// CHECK-DAG:     %[[SHAPE:.*]] = fir.shape %[[DIMS0]]#1, %[[DIMS1]]#1 : (index, index) -> !fir.shape<2>
// CHECK-DAG:     %[[COOR:.*]] = fir.array_coor %[[ADDR]](%[[SHAPE]]) %c1, %c2 : (!fir.ref<!fir.array<?x?xf32>, volatile>, !fir.shape<2>, index, index) -> !fir.ref<f32, volatile>
// CHECK:         fir.store %{{.*}} to %[[COOR]] : !fir.ref<f32, volatile>

// The contiguity of an assumed-shape dummy argument is unknown.
// subroutine test_assumed_shape(x)
//   real :: x(:, :)
//   !$acc serial present(x)
//   x(1, 2) = 1.0
//   !$acc end serial
// end subroutine
func.func @_QPtest_assumed_shape(%arg0: !fir.box<!fir.array<?x?xf32>> {fir.bindc_name = "x"}) {
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 1.000000e+00 : f32
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_assumed_shapeEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %2 = fir.rebox %1 : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %3 = acc.present var(%2 : !fir.box<!fir.array<?x?xf32>>) name("x") -> !fir.box<!fir.array<?x?xf32>>
  acc.serial dataOperands(%3 : !fir.box<!fir.array<?x?xf32>>) {
    %4 = fir.dummy_scope : !fir.dscope
    %5 = fir.declare %3 dummy_scope %4 arg 1 uniq_name("_QFtest_assumed_shapeEx") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
    %6 = fir.array_coor %5 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
    fir.store %cst to %6 : !fir.ref<f32>
    acc.yield
  }
  acc.delete accVar(%3 : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_present) name("x")
  return
}
// CHECK-LABEL: func.func @_QPtest_assumed_shape(
// CHECK:         acc.serial
// CHECK:           %[[X:.*]] = fir.declare %{{.*}} uniq_name("_QFtest_assumed_shapeEx")
// CHECK-NOT:       fir.box_addr
// CHECK:           fir.array_coor %[[X]] %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
// CHECK-NOT:       fir.box_addr
// CHECK:           acc.yield

// A partial section is not known to be contiguous.
// subroutine test_partial_section(q, n, m)
//   integer :: n, m
//   real :: q(n, n)
//   associate (u => q(1:m, :))
//     u(1, 2) = 1.0
//   end associate
// end subroutine
func.func @_QPtest_partial_section(%arg0: !fir.ref<!fir.array<?x?xf32>> {fir.bindc_name = "q"}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}, %arg2: !fir.ref<i32> {fir.bindc_name = "m"}) {
  %c2 = arith.constant 2 : index
  %cst = arith.constant 1.000000e+00 : f32
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFtest_partial_sectionEm") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_partial_sectionEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %3 = fir.load %2 : !fir.ref<i32>
  %4 = fir.convert %3 : (i32) -> index
  %5 = arith.maxsi %4, %c0 : index
  %6 = fir.shape %5, %5 : (index, index) -> !fir.shape<2>
  %7 = fir.declare %arg0(%6) dummy_scope %0 arg 1 uniq_name("_QFtest_partial_sectionEq") : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<?x?xf32>>
  %8 = fir.load %1 : !fir.ref<i32>
  %9 = fir.convert %8 : (i32) -> index
  %10 = fir.slice %c1, %9, %c1, %c1, %5, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %11 = fir.embox %7(%6) [%10] : (!fir.ref<!fir.array<?x?xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<?x?xf32>>
  %12 = fir.declare %11 scope %0 uniq_name("_QFtest_partial_sectionEu") : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %13 = fir.array_coor %12 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
  fir.store %cst to %13 : !fir.ref<f32>
  return
}
// CHECK-LABEL: func.func @_QPtest_partial_section(
// CHECK:         %[[U:.*]] = fir.declare %{{.*}} uniq_name("_QFtest_partial_sectionEu")
// CHECK-NOT:     fir.box_addr
// CHECK:         fir.array_coor %[[U]] %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
// CHECK-NOT:     fir.box_addr
// CHECK:         return

// The CONTIGUOUS attribute of an OPTIONAL dummy argument is not trusted
// until issue #256277 is fixed.
// subroutine test_optional(x)
//   real, optional, contiguous :: x(:, :)
//   if (present(x)) x(1, 2) = 1.0
// end subroutine
func.func @_QPtest_optional(%arg0: !fir.box<!fir.array<?x?xf32>> {fir.bindc_name = "x", fir.contiguous, fir.optional}) {
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 1.000000e+00 : f32
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_optionalEx") fortran_attrs<contiguous, optional> : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %2 = fir.is_present %1 : (!fir.box<!fir.array<?x?xf32>>) -> i1
  fir.if %2 {
    %3 = fir.array_coor %1 %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
    fir.store %cst to %3 : !fir.ref<f32>
  }
  return
}
// CHECK-LABEL: func.func @_QPtest_optional(
// CHECK:         %[[X:.*]] = fir.declare %{{.*}} uniq_name("_QFtest_optionalEx") fortran_attrs<contiguous, optional>
// CHECK:         fir.if
// CHECK-NOT:       fir.box_addr
// CHECK:           fir.array_coor %[[X]] %c1, %c2 : (!fir.box<!fir.array<?x?xf32>>, index, index) -> !fir.ref<f32>
// CHECK-NOT:       fir.box_addr
// CHECK:         return

// The accesses through acc.cache to an OPTIONAL dummy argument with the
// CONTIGUOUS attribute are not rewritten.
// subroutine test_optional_cache(x, n)
//   integer :: n, i
//   real, optional, contiguous :: x(:, :)
//   if (present(x)) then
//     !$acc parallel loop copy(x)
//     do i = 1, n
//       !$acc cache(x(1:3, i:i))
//       x(2, i) = x(2, i) + 2.
//     end do
//   end if
// end subroutine
func.func @_QPtest_optional_cache(%arg0: !fir.box<!fir.array<?x?xf32>> {fir.bindc_name = "x", fir.contiguous, fir.optional}, %arg1: !fir.ref<i32> {fir.bindc_name = "n"}) {
  %cst = arith.constant 2.000000e+00 : f32
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c1_i32 = arith.constant 1 : i32
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFtest_optional_cacheEi"}>
  %2 = fir.declare %1 uniq_name("_QFtest_optional_cacheEi") : (!fir.ref<i32>) -> !fir.ref<i32>
  %3 = fir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFtest_optional_cacheEn") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %4 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_optional_cacheEx") fortran_attrs<contiguous, optional> : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
  %5 = fir.rebox %4 optional : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
  %6 = fir.is_present %4 : (!fir.box<!fir.array<?x?xf32>>) -> i1
  fir.if %6 {
    %7 = acc.copyin var(%5 : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_copy) name("x") -> !fir.box<!fir.array<?x?xf32>>
    acc.parallel combined(loop) dataOperands(%7 : !fir.box<!fir.array<?x?xf32>>) {
      %8 = fir.dummy_scope : !fir.dscope
      %9 = fir.declare %7 dummy_scope %8 arg 1 uniq_name("_QFtest_optional_cacheEx") fortran_attrs<contiguous, optional> : (!fir.box<!fir.array<?x?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?x?xf32>>
      %10 = fir.load %3 : !fir.ref<i32>
      %11 = acc.private varPtr(%2 : !fir.ref<i32>) recipe(@privatization_ref_i32) implicit(true) name("i") -> !fir.ref<i32>
      acc.loop combined(parallel) private(%11 : !fir.ref<i32>) control(%arg2 : i32) = (%c1_i32 : i32) to (%10 : i32)  step (%c1_i32 : i32) {
        %12 = fir.declare %11 uniq_name("_QFtest_optional_cacheEi") : (!fir.ref<i32>) -> !fir.ref<i32>
        fir.store %arg2 to %12 : !fir.ref<i32>
        %13 = fir.is_present %9 : (!fir.box<!fir.array<?x?xf32>>) -> i1
        %14 = fir.if %13 -> (index) {
          %29:3 = fir.box_dims %9, %c0 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
          fir.result %29#2 : index
        } else {
          fir.result %c0 : index
        }
        %15 = fir.if %13 -> (index) {
          %29:3 = fir.box_dims %9, %c0 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
          fir.result %29#1 : index
        } else {
          fir.result %c0 : index
        }
        %16 = acc.bounds lowerbound(%c0 : index) upperbound(%c2 : index) extent(%15 : index) stride(%14 : index) startIdx(%c1 : index) strideInBytes(true)
        %17 = fir.if %13 -> (index) {
          %29:3 = fir.box_dims %9, %c1 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
          fir.result %29#2 : index
        } else {
          fir.result %c0 : index
        }
        %18 = fir.load %12 : !fir.ref<i32>
        %19 = fir.convert %18 : (i32) -> index
        %20 = arith.subi %19, %c1 : index
        %21 = fir.if %13 -> (index) {
          %29:3 = fir.box_dims %9, %c1 : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
          fir.result %29#1 : index
        } else {
          fir.result %c0 : index
        }
        %22 = acc.bounds lowerbound(%20 : index) upperbound(%20 : index) extent(%21 : index) stride(%17 : index) startIdx(%c1 : index) strideInBytes(true)
        %23 = acc.cache var(%9 : !fir.box<!fir.array<?x?xf32>>) bounds(%16, %22) structured(false) name("x(1:3,i:i)") -> !fir.box<!fir.array<?x?xf32>>
        %24 = fir.declare %23 uniq_name("_QFtest_optional_cacheEx") fortran_attrs<contiguous, optional> : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<!fir.array<?x?xf32>>
        %25 = fir.convert %18 : (i32) -> i64
        %26 = fir.array_coor %24 %c2, %25 : (!fir.box<!fir.array<?x?xf32>>, index, i64) -> !fir.ref<f32>
        %27 = fir.load %26 : !fir.ref<f32>
        %28 = arith.addf %27, %cst fastmath<contract> : f32
        fir.store %28 to %26 : !fir.ref<f32>
        acc.yield
      } inclusiveUpperbound(array<i1: true>) independent
      acc.yield
    }
    acc.copyout accVar(%7 : !fir.box<!fir.array<?x?xf32>>) to var(%5 : !fir.box<!fir.array<?x?xf32>>) dataClause(acc_copy) name("x")
  }
  return
}
// CHECK-LABEL: func.func @_QPtest_optional_cache(
// CHECK:             %[[CACHE:.*]] = acc.cache var(%{{.*}} : !fir.box<!fir.array<?x?xf32>>) bounds(%{{.*}}, %{{.*}}) structured(false) name("x(1:3,i:i)")
// CHECK:             %[[X:.*]] = fir.declare %[[CACHE]] uniq_name("_QFtest_optional_cacheEx") fortran_attrs<contiguous, optional>
// CHECK-NOT:         fir.box_addr
// CHECK:             fir.array_coor %[[X]] %c2, %{{.*}} : (!fir.box<!fir.array<?x?xf32>>, index, i64) -> !fir.ref<f32>
// CHECK-NOT:         fir.box_addr
// CHECK:             acc.yield

// An allocatable array is contiguous, but the elements of a polymorphic array
// are apart by the size of the dynamic type, which may be larger than the size
// of the declared type.
// module types
//   type t
//     integer :: i
//   end type t
// end module types
// subroutine test_polymorphic(x)
//   use types
//   class(t), allocatable :: x(:)
//   !$acc serial present(x)
//   x(2)%i = 1
//   !$acc end serial
// end subroutine
func.func @_QPtest_polymorphic(%arg0: !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>> {fir.bindc_name = "x"}) {
  %c2 = arith.constant 2 : index
  %c1_i32 = arith.constant 1 : i32
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_polymorphicEx") fortran_attrs<allocatable> : (!fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>, !fir.dscope) -> !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
  %2 = acc.present varPtr(%1 : !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>) name("x") -> !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
  acc.serial dataOperands(%2 : !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>) {
    %3 = fir.dummy_scope : !fir.dscope
    %4 = fir.declare %2 dummy_scope %3 arg 1 uniq_name("_QFtest_polymorphicEx") fortran_attrs<allocatable> : (!fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>, !fir.dscope) -> !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
    %5 = fir.load %4 : !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
    %c0 = arith.constant 0 : index
    %6:3 = fir.box_dims %5, %c0 : (!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>, index) -> (index, index, index)
    %7 = fir.shift %6#0 : (index) -> !fir.shift<1>
    %8 = fir.array_coor %5(%7) %c2 : (!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QMtypesTt{i:i32}>>
    %9 = fir.embox %8 source_box %5 : (!fir.ref<!fir.type<_QMtypesTt{i:i32}>>, !fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>) -> !fir.class<!fir.type<_QMtypesTt{i:i32}>>
    %10 = fir.field_index i, !fir.type<_QMtypesTt{i:i32}>
    %11 = fir.coordinate_of %9, i : (!fir.class<!fir.type<_QMtypesTt{i:i32}>>) -> !fir.ref<i32>
    fir.store %c1_i32 to %11 : !fir.ref<i32>
    acc.yield
  }
  acc.delete accPtr(%2 : !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>) dataClause(acc_present) name("x")
  return
}
// CHECK-LABEL: func.func @_QPtest_polymorphic(
// CHECK:         acc.serial
// CHECK:           %[[X:.*]] = fir.load %{{.*}} : !fir.ref<!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>>
// CHECK-NOT:       fir.box_addr
// CHECK:           fir.array_coor %[[X]](%{{.*}}) %c2 : (!fir.class<!fir.heap<!fir.array<?x!fir.type<_QMtypesTt{i:i32}>>>>, !fir.shift<1>, index) -> !fir.ref<!fir.type<_QMtypesTt{i:i32}>>
// CHECK-NOT:       fir.box_addr
// CHECK:           acc.yield
