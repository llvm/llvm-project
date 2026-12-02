
// RUN: fir-opt --mif-access-conversion --mif-convert %s | FileCheck %s

func.func @_QPtest_coarray_get_scalar() {
  %cst = arith.constant 2.000000e+00 : f32
  %c2_i64 = arith.constant 2 : i64
  %0 = fir.alloca f32 <{bindc_name = ".tmp"}>
  %1 = fir.dummy_scope : !fir.dscope
  %2 = fir.address_of(@_QFtest_coarray_get_scalarEa) : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  %3 = fir.declare %2 uniq_name("_QFtest_coarray_get_scalarEa") : (!fir.ref<!fir.box<!fir.heap<f32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  %4 = fir.alloca f32 <{bindc_name = "b", uniq_name = "_QFtest_coarray_get_scalarEb"}>
  %5 = fir.declare %4 uniq_name("_QFtest_coarray_get_scalarEb") : (!fir.ref<f32>) -> !fir.ref<f32>
  fir.store %cst to %5 : !fir.ref<f32>
  %6 = fir.load %3 : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  %7 = fir.box_addr %6 : (!fir.box<!fir.heap<f32>, corank:1>) -> !fir.heap<f32>
  %8 = fir.declare %0 uniq_name(".tmp") : (!fir.ref<f32>) -> !fir.ref<f32>
  mif.get_coarray from %7[%c2_i64] to %8 : (!fir.heap<f32>, i64, !fir.ref<f32>) -> ()
  %9 = fir.load %8 : !fir.ref<f32>
  fir.store %9 to %5 : !fir.ref<f32>
  return
}

// CHECK-LABEL: func.func @_QPtest_coarray_get_scalar() {
// CHECK:  %[[VAL_0:.*]] = fir.alloca !fir.box<f32>
// CHECK:  %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
// CHECK:  %[[VAL_2:.*]] = fir.alloca i32
// CHECK:  %[[VAL_3:.*]] = fir.alloca i64
// CHECK:  %[[VAL_4:.*]] = fir.alloca i64
// CHECK:  %[[CST:.*]] = arith.constant 2.000000e+00 : f32
// CHECK:  %[[C2_I64:.*]] = arith.constant 2 : i64
// CHECK:  %[[VAL_5:.*]] = fir.alloca f32 <{bindc_name = ".tmp"}>
// CHECK:  %[[VAL_6:.*]] = fir.dummy_scope : !fir.dscope
// CHECK:  %[[VAL_7:.*]] = fir.address_of(@_QFtest_coarray_get_scalarEa) : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
// CHECK:  %[[VAL_8:.*]] = fir.declare %[[VAL_7]] uniq_name("_QFtest_coarray_get_scalarEa") : (!fir.ref<!fir.box<!fir.heap<f32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
// CHECK:  %[[VAL_9:.*]] = fir.alloca f32 <{bindc_name = "b", uniq_name = "_QFtest_coarray_get_scalarEb"}>
// CHECK:  %[[VAL_10:.*]] = fir.declare %[[VAL_9]] uniq_name("_QFtest_coarray_get_scalarEb") : (!fir.ref<f32>) -> !fir.ref<f32>
// CHECK:  fir.store %[[CST]] to %[[VAL_10]] : !fir.ref<f32>
// CHECK:  %[[VAL_11:.*]] = fir.load %[[VAL_8]] : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
// CHECK:  %[[VAL_12:.*]] = fir.box_addr %[[VAL_11]] : (!fir.box<!fir.heap<f32>, corank:1>) -> !fir.heap<f32>
// CHECK:  %[[VAL_13:.*]] = fir.declare %[[VAL_5]] uniq_name(".tmp") : (!fir.ref<f32>) -> !fir.ref<f32>
// CHECK:  %[[C4_I64:.*]] = arith.constant 4 : i64
// CHECK:  fir.store %[[C4_I64]] to %[[VAL_4]] : !fir.ref<i64>
// CHECK:  %[[VAL_14:.*]] = fir.address_of(@_QFtest_coarray_get_scalarEa_coarray_handle) : !fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>
// CHECK:  %[[VAL_15:.*]] = fir.absent !fir.ref<i32>
// CHECK:  %[[VAL_16:.*]] = fir.absent !fir.box<!fir.char<1,?>>
// CHECK:  %[[C0_I64:.*]] = arith.constant 0 : i64
// CHECK:  fir.store %[[C0_I64]] to %[[VAL_3]] : !fir.ref<i64>
// CHECK:  %[[C0:.*]] = arith.constant 0 : index
// CHECK:  %[[VAL_17:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
// CHECK:  fir.store %[[C2_I64]] to %[[VAL_17]] : !fir.ref<i64>
// CHECK:  %[[VAL_18:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
// CHECK:  %[[VAL_19:.*]] = fir.absent !fir.ref<i32>
// CHECK:  %[[VAL_20:.*]] = fir.convert %[[VAL_14]] : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>) -> !fir.ref<none>
// CHECK:  %[[VAL_21:.*]] = fir.convert %[[VAL_18]] : (!fir.box<!fir.array<1xi64>>) -> !fir.box<!fir.array<?xi64>>
// CHECK:  fir.call @_QMprifPprif_initial_team_index(%[[VAL_20]], %[[VAL_21]], %[[VAL_2]], %[[VAL_19]]) : (!fir.ref<none>, !fir.box<!fir.array<?xi64>>, !fir.ref<i32>, !fir.ref<i32>) -> ()
// CHECK:  %[[VAL_22:.*]] = fir.embox %[[VAL_13]] : (!fir.ref<f32>) -> !fir.box<f32>
// CHECK:  fir.store %[[VAL_22]] to %[[VAL_0]] : !fir.ref<!fir.box<f32>>
// CHECK:  %[[VAL_23:.*]] = fir.convert %[[VAL_14]] : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>) -> !fir.ref<none>
// CHECK:  %[[VAL_24:.*]] = fir.convert %[[VAL_0]] : (!fir.ref<!fir.box<f32>>) -> !fir.ptr<none>
// CHECK:  fir.call @_QMprifPprif_get(%[[VAL_2]], %[[VAL_23]], %[[VAL_3]], %[[VAL_24]], %[[VAL_4]], %[[VAL_15]], %[[VAL_16]], %[[VAL_16]]) : (!fir.ref<i32>, !fir.ref<none>, !fir.ref<i64>, !fir.ptr<none>, !fir.ref<i64>, !fir.ref<i32>, !fir.box<!fir.char<1,?>>, !fir.box<!fir.char<1,?>>) -> ()
// CHECK:  %[[VAL_25:.*]] = fir.load %[[VAL_13]] : !fir.ref<f32>
// CHECK:  fir.store %[[VAL_25]] to %[[VAL_10]] : !fir.ref<f32>
// CHECK:  return

