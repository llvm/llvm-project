// RUN: fir-opt --mif-access-conversion --mif-convert %s | FileCheck %s

func.func @_QPtest_coarray_put_scalar() {
  %c2_i64 = arith.constant 2 : i64
  %cst = arith.constant 3.000000e+00 : f32
  %cst_0 = arith.constant 2.000000e+00 : f32
  %0 = fir.alloca f32
  %1 = fir.dummy_scope : !fir.dscope
  %2 = fir.address_of(@_QFtest_coarray_put_scalarEa) : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  %3 = fir.declare %2 uniq_name("_QFtest_coarray_put_scalarEa") : (!fir.ref<!fir.box<!fir.heap<f32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  %4 = fir.load %3 : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  %5 = fir.box_addr %4 : (!fir.box<!fir.heap<f32>, corank:1>) -> !fir.heap<f32>
  fir.store %cst_0 to %5 : !fir.heap<f32>
  fir.store %cst to %0 : !fir.ref<f32>
  mif.put_coarray from %0 to %3[%c2_i64] : (!fir.ref<!fir.box<!fir.heap<f32>, corank:1>>, i64, !fir.ref<f32>) -> ()
  return
}

// CHECK-LABEL: func.func @_QPtest_coarray_put_scalar() {
// CHECK:  %[[VAL_0:.*]] = fir.alloca !fir.box<f32>
// CHECK:  %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
// CHECK:  %[[VAL_2:.*]] = fir.alloca i32
// CHECK:  %[[VAL_3:.*]] = fir.alloca i64
// CHECK:  %[[VAL_4:.*]] = fir.alloca i64
// CHECK:  %[[C2_I64:.*]] = arith.constant 2 : i64
// CHECK:  %[[CST:.*]] = arith.constant 3.000000e+00 : f32
// CHECK:  %[[CST_0:.*]] = arith.constant 2.000000e+00 : f32
// CHECK:  %[[VAL_5:.*]] = fir.alloca f32
// CHECK:  %[[VAL_6:.*]] = fir.dummy_scope : !fir.dscope
// CHECK:  %[[VAL_7:.*]] = fir.address_of(@_QFtest_coarray_put_scalarEa) : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
// CHECK:  %[[VAL_8:.*]] = fir.declare %[[VAL_7]] uniq_name("_QFtest_coarray_put_scalarEa") : (!fir.ref<!fir.box<!fir.heap<f32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
// CHECK:  %[[VAL_9:.*]] = fir.load %[[VAL_8]] : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
// CHECK:  %[[VAL_10:.*]] = fir.box_addr %[[VAL_9]] : (!fir.box<!fir.heap<f32>, corank:1>) -> !fir.heap<f32>
// CHECK:  fir.store %[[CST_0]] to %[[VAL_10]] : !fir.heap<f32>
// CHECK:  fir.store %[[CST]] to %[[VAL_5]] : !fir.ref<f32>
// CHECK:  %[[VAL_11:.*]] = fir.load %[[VAL_8]] : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
// CHECK:  %[[VAL_12:.*]] = fir.box_elesize %[[VAL_11]] : (!fir.box<!fir.heap<f32>, corank:1>) -> i64
// CHECK:  fir.store %[[VAL_12]] to %[[VAL_4]] : !fir.ref<i64>
// CHECK:  %[[VAL_13:.*]] = fir.address_of(@_QFtest_coarray_put_scalarEa_coarray_handle) : !fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>
// CHECK:  %[[VAL_14:.*]] = fir.absent !fir.ref<i32>
// CHECK:  %[[VAL_15:.*]] = fir.absent !fir.box<!fir.char<1,?>>
// CHECK:  %[[C0_I64:.*]] = arith.constant 0 : i64
// CHECK:  fir.store %[[C0_I64]] to %[[VAL_3]] : !fir.ref<i64>
// CHECK:  %[[C0:.*]] = arith.constant 0 : index
// CHECK:  %[[VAL_16:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
// CHECK:  fir.store %[[C2_I64]] to %[[VAL_16]] : !fir.ref<i64>
// CHECK:  %[[VAL_17:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
// CHECK:  %[[VAL_18:.*]] = fir.absent !fir.ref<i32>
// CHECK:  %[[VAL_19:.*]] = fir.convert %[[VAL_13]] : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>) -> !fir.ref<none>
// CHECK:  %[[VAL_20:.*]] = fir.convert %[[VAL_17]] : (!fir.box<!fir.array<1xi64>>) -> !fir.box<!fir.array<?xi64>>
// CHECK:  fir.call @_QMprifPprif_initial_team_index(%[[VAL_19]], %[[VAL_20]], %[[VAL_2]], %[[VAL_18]]) : (!fir.ref<none>, !fir.box<!fir.array<?xi64>>, !fir.ref<i32>, !fir.ref<i32>) -> ()
// CHECK:  %[[VAL_21:.*]] = fir.embox %[[VAL_5]] : (!fir.ref<f32>) -> !fir.box<f32>
// CHECK:  fir.store %[[VAL_21]] to %[[VAL_0]] : !fir.ref<!fir.box<f32>>
// CHECK:  %[[VAL_22:.*]] = fir.convert %[[VAL_13]] : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>) -> !fir.ref<none>
// CHECK:  %[[VAL_23:.*]] = fir.convert %[[VAL_0]] : (!fir.ref<!fir.box<f32>>) -> !fir.ptr<none>
// CHECK:  fir.call @_QMprifPprif_put(%[[VAL_2]], %[[VAL_22]], %[[VAL_3]], %[[VAL_23]], %[[VAL_4]], %[[VAL_14]], %[[VAL_15]], %[[VAL_15]]) : (!fir.ref<i32>, !fir.ref<none>, !fir.ref<i64>, !fir.ptr<none>, !fir.ref<i64>, !fir.ref<i32>, !fir.box<!fir.char<1,?>>, !fir.box<!fir.char<1,?>>) -> ()
// CHECK:  return

func.func @_QPtest_coarray_put_array() {
  %0 = fir.alloca !fir.box<!fir.array<3x4xi32>>
  %c2_i64 = arith.constant 2 : i64
  %c2_i32 = arith.constant 2 : i32
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c3 = arith.constant 3 : index
  %c1_i32 = arith.constant 1 : i32
  %1 = fir.alloca i32
  %2 = fir.dummy_scope : !fir.dscope
  %3 = fir.address_of(@_QFtest_coarray_put_arrayEa) : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
  %4 = fir.declare %3 uniq_name("_QFtest_coarray_put_arrayEa") : (!fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
  %5 = fir.alloca i32 <{bindc_name = "me", uniq_name = "_QFtest_coarray_put_arrayEme"}>
  %6 = fir.declare %5 uniq_name("_QFtest_coarray_put_arrayEme") : (!fir.ref<i32>) -> !fir.ref<i32>
  %7 = mif.this_image : () -> i32
  fir.store %7 to %6 : !fir.ref<i32>
  %8 = fir.load %6 : !fir.ref<i32>
  %9 = arith.cmpi eq, %8, %c1_i32 : i32
  fir.if %9 {
    %10 = fir.address_of(@_QQro.3x4xi4.0) : !fir.ref<!fir.array<3x4xi32>>
    %11 = fir.shape %c3, %c4 : (index, index) -> !fir.shape<2>
    %12 = fir.declare %10(%11) uniq_name("_QQro.3x4xi4.0") fortran_attrs<parameter> : (!fir.ref<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.ref<!fir.array<3x4xi32>>
    %13 = fir.load %4 : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
    %c0 = arith.constant 0 : index
    %14:3 = fir.box_dims %13, %c0 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
    %c1 = arith.constant 1 : index
    %15:3 = fir.box_dims %13, %c1 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
    %16 = fir.shape %c3, %c4 : (index, index) -> !fir.shape<2>
    %17 = fir.embox %12(%16) : (!fir.ref<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x4xi32>>
    %18 = fir.box_addr %13 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>) -> !fir.heap<!fir.array<3x4xi32>>
    %c0_0 = arith.constant 0 : index
    %19:3 = fir.box_dims %13, %c0_0 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
    %c1_1 = arith.constant 1 : index
    %20:3 = fir.box_dims %13, %c1_1 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
    %21 = fir.shape %19#1, %20#1 : (index, index) -> !fir.shape<2>
    %22 = fir.embox %18(%21) : (!fir.heap<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x4xi32>>
    fir.store %22 to %0 : !fir.ref<!fir.box<!fir.array<3x4xi32>>>
    %23 = fir.address_of(@_QQclXdbeb032a301814e242c6c1cdfa79a631) : !fir.ref<!fir.char<1,26>>
    %c29_i32 = arith.constant 29 : i32
    %24 = fir.convert %0 : (!fir.ref<!fir.box<!fir.array<3x4xi32>>>) -> !fir.ref<!fir.box<none>>
    %25 = fir.convert %17 : (!fir.box<!fir.array<3x4xi32>>) -> !fir.box<none>
    %26 = fir.convert %23 : (!fir.ref<!fir.char<1,26>>) -> !fir.ref<i8>
    fir.call @_FortranAAssignSimple(%24, %25, %26, %c29_i32) : (!fir.ref<!fir.box<none>>, !fir.box<none>, !fir.ref<i8>, i32) -> ()
  } else {
    %10 = fir.load %4 : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
    %c0 = arith.constant 0 : index
    %11:3 = fir.box_dims %10, %c0 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
    %c1 = arith.constant 1 : index
    %12:3 = fir.box_dims %10, %c1 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
    %13 = fir.shift %11#0, %12#0 : (index, index) -> !fir.shift<2>
    %14 = fir.array_coor %10(%13) %c2, %c3 : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, !fir.shift<2>, index, index) -> !fir.ref<i32>
    fir.store %c2_i32 to %1 : !fir.ref<i32>
    mif.put_coarray from %1 to %14[%c2_i64] : (!fir.ref<i32>, i64, !fir.ref<i32>) -> ()
  }
  return
}

// CHECK-LABEL: func.func @_QPtest_coarray_put_array() {
// CHECK:  %[[VAL_0:.*]] = fir.alloca !fir.box<i32>
// CHECK:  %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
// CHECK:  %[[VAL_2:.*]] = fir.alloca i32
// CHECK:  %[[VAL_3:.*]] = fir.alloca i64
// CHECK:  %[[VAL_4:.*]] = fir.alloca i64
// CHECK:  %[[VAL_5:.*]] = fir.alloca i32
// CHECK:  %[[C29_I32:.*]] = arith.constant 29 : i32
// CHECK:  %[[C1:.*]] = arith.constant 1 : index
// CHECK:  %[[C0:.*]] = arith.constant 0 : index
// CHECK:  %[[C1_I32:.*]] = arith.constant 1 : i32
// CHECK:  %[[C3:.*]] = arith.constant 3 : index
// CHECK:  %[[C4:.*]] = arith.constant 4 : index
// CHECK:  %[[C2:.*]] = arith.constant 2 : index
// CHECK:  %[[C2_I32:.*]] = arith.constant 2 : i32
// CHECK:  %[[C2_I64:.*]] = arith.constant 2 : i64
// CHECK:  %[[VAL_6:.*]] = fir.alloca !fir.box<!fir.array<3x4xi32>>
// CHECK:  %[[VAL_7:.*]] = fir.alloca i32
// CHECK:  %[[VAL_8:.*]] = fir.dummy_scope : !fir.dscope
// CHECK:  %[[VAL_9:.*]] = fir.address_of(@_QFtest_coarray_put_arrayEa) : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
// CHECK:  %[[VAL_10:.*]] = fir.declare %[[VAL_9]] uniq_name("_QFtest_coarray_put_arrayEa") : (!fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
// CHECK:  %[[VAL_11:.*]] = fir.alloca i32 <{bindc_name = "me", uniq_name = "_QFtest_coarray_put_arrayEme"}>
// CHECK:  %[[VAL_12:.*]] = fir.declare %[[VAL_11]] uniq_name("_QFtest_coarray_put_arrayEme") : (!fir.ref<i32>) -> !fir.ref<i32>
// CHECK:  %[[VAL_13:.*]] = fir.absent !fir.ref<none>
// CHECK:  fir.call @_QMprifPprif_this_image_no_coarray(%[[VAL_13]], %[[VAL_5]]) : (!fir.ref<none>, !fir.ref<i32>) -> ()
// CHECK:  %[[VAL_14:.*]] = fir.load %[[VAL_5]] : !fir.ref<i32>
// CHECK:  fir.store %[[VAL_14]] to %[[VAL_12]] : !fir.ref<i32>
// CHECK:  %[[VAL_15:.*]] = fir.load %[[VAL_12]] : !fir.ref<i32>
// CHECK:  %[[VAL_16:.*]] = arith.cmpi eq, %[[VAL_15]], %[[C1_I32]] : i32
// CHECK:  fir.if %[[VAL_16]] {
// CHECK:    %[[VAL_17:.*]] = fir.address_of(@_QQro.3x4xi4.0) : !fir.ref<!fir.array<3x4xi32>>
// CHECK:    %[[VAL_18:.*]] = fir.shape %[[C3]], %[[C4]] : (index, index) -> !fir.shape<2>
// CHECK:    %[[VAL_19:.*]] = fir.declare %[[VAL_17]](%[[VAL_18]]) uniq_name("_QQro.3x4xi4.0") fortran_attrs<parameter> : (!fir.ref<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.ref<!fir.array<3x4xi32>>
// CHECK:    %[[VAL_20:.*]] = fir.load %[[VAL_10]] : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
// CHECK:    %[[VAL_21:.*]] = fir.shape %[[C3]], %[[C4]] : (index, index) -> !fir.shape<2>
// CHECK:    %[[VAL_22:.*]] = fir.embox %[[VAL_19]](%[[VAL_21]]) : (!fir.ref<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x4xi32>>
// CHECK:    %[[VAL_23:.*]] = fir.box_addr %[[VAL_20]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>) -> !fir.heap<!fir.array<3x4xi32>>
// CHECK:    %[[VAL_24:.*]]:3 = fir.box_dims %[[VAL_20]], %[[C0]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
// CHECK:    %[[VAL_25:.*]]:3 = fir.box_dims %[[VAL_20]], %[[C1]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
// CHECK:    %[[VAL_26:.*]] = fir.shape %[[VAL_24]]#1, %[[VAL_25]]#1 : (index, index) -> !fir.shape<2>
// CHECK:    %[[VAL_27:.*]] = fir.embox %[[VAL_23]](%[[VAL_26]]) : (!fir.heap<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x4xi32>>
// CHECK:    fir.store %[[VAL_27]] to %[[VAL_6]] : !fir.ref<!fir.box<!fir.array<3x4xi32>>>
// CHECK:    %[[VAL_28:.*]] = fir.address_of(@_QQclXdbeb032a301814e242c6c1cdfa79a631) : !fir.ref<!fir.char<1,{{[0-9]+}}>>
// CHECK:    %[[VAL_29:.*]] = fir.convert %[[VAL_6]] : (!fir.ref<!fir.box<!fir.array<3x4xi32>>>) -> !fir.ref<!fir.box<none>>
// CHECK:    %[[VAL_30:.*]] = fir.convert %[[VAL_22]] : (!fir.box<!fir.array<3x4xi32>>) -> !fir.box<none>
// CHECK:    %[[VAL_31:.*]] = fir.convert %[[VAL_28]] : (!fir.ref<!fir.char<1,{{[0-9]+}}>>) -> !fir.ref<i8>
// CHECK:    fir.call @_FortranAAssignSimple(%[[VAL_29]], %[[VAL_30]], %[[VAL_31]], %[[C29_I32]]) : (!fir.ref<!fir.box<none>>, !fir.box<none>, !fir.ref<i8>, i32) -> ()
// CHECK:  } else {
// CHECK:    %[[VAL_17:.*]] = fir.load %[[VAL_10]] : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
// CHECK:    %[[VAL_18:.*]]:3 = fir.box_dims %[[VAL_17]], %[[C0]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
// CHECK:    %[[VAL_19:.*]]:3 = fir.box_dims %[[VAL_17]], %[[C1]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
// CHECK:    %[[VAL_20:.*]] = fir.shift %[[VAL_18]]#0, %[[VAL_19]]#0 : (index, index) -> !fir.shift<2>
// CHECK:    %[[VAL_21:.*]] = fir.array_coor %[[VAL_17]](%[[VAL_20]]) %[[C2]], %[[C3]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, !fir.shift<2>, index, index) -> !fir.ref<i32>
// CHECK:    fir.store %[[C2_I32]] to %[[VAL_7]] : !fir.ref<i32>
// CHECK:    %[[C4_I64:.*]] = arith.constant 4 : i64
// CHECK:    fir.store %[[C4_I64]] to %[[VAL_4]] : !fir.ref<i64>
// CHECK:    %[[VAL_22:.*]] = fir.address_of(@_QFtest_coarray_put_arrayEa_coarray_handle) : !fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>
// CHECK:    %[[VAL_23:.*]] = fir.absent !fir.ref<i32>
// CHECK:    %[[VAL_24:.*]] = fir.absent !fir.box<!fir.char<1,?>>
// CHECK:    %[[C0_I64:.*]] = arith.constant 0 : i64
// CHECK:    %[[C0_0:.*]] = arith.constant 0 : index
// CHECK:    %[[VAL_25:.*]]:3 = fir.box_dims %[[VAL_17]], %[[C0_0]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
// CHECK:    %[[VAL_26:.*]] = fir.convert %[[VAL_25]]#2 : (index) -> i64
// CHECK:    %[[VAL_27:.*]] = arith.subi %[[C2]], %[[VAL_25]]#0 : index
// CHECK:    %[[VAL_28:.*]] = fir.convert %[[VAL_27]] : (index) -> i64
// CHECK:    %[[VAL_29:.*]] = arith.muli %[[VAL_28]], %[[VAL_26]] : i64
// CHECK:    %[[VAL_30:.*]] = arith.addi %[[C0_I64]], %[[VAL_29]] : i64
// CHECK:    %[[C1_1:.*]] = arith.constant 1 : index
// CHECK:    %[[VAL_31:.*]]:3 = fir.box_dims %[[VAL_17]], %[[C1_1]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
// CHECK:    %[[VAL_32:.*]] = fir.convert %[[VAL_31]]#2 : (index) -> i64
// CHECK:    %[[VAL_33:.*]] = arith.subi %[[C3]], %[[VAL_31]]#0 : index
// CHECK:    %[[VAL_34:.*]] = fir.convert %[[VAL_33]] : (index) -> i64
// CHECK:    %[[VAL_35:.*]] = arith.muli %[[VAL_34]], %[[VAL_32]] : i64
// CHECK:    %[[VAL_36:.*]] = arith.addi %[[VAL_30]], %[[VAL_35]] : i64
// CHECK:    fir.store %[[VAL_36]] to %[[VAL_3]] : !fir.ref<i64>
// CHECK:    %[[C0_2:.*]] = arith.constant 0 : index
// CHECK:    %[[VAL_37:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0_2]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
// CHECK:    fir.store %[[C2_I64]] to %[[VAL_37]] : !fir.ref<i64>
// CHECK:    %[[VAL_38:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
// CHECK:    %[[VAL_39:.*]] = fir.absent !fir.ref<i32>
// CHECK:    %[[VAL_40:.*]] = fir.convert %[[VAL_22]] : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>) -> !fir.ref<none>
// CHECK:    %[[VAL_41:.*]] = fir.convert %[[VAL_38]] : (!fir.box<!fir.array<1xi64>>) -> !fir.box<!fir.array<?xi64>>
// CHECK:    fir.call @_QMprifPprif_initial_team_index(%[[VAL_40]], %[[VAL_41]], %[[VAL_2]], %[[VAL_39]]) : (!fir.ref<none>, !fir.box<!fir.array<?xi64>>, !fir.ref<i32>, !fir.ref<i32>) -> ()
// CHECK:    %[[VAL_42:.*]] = fir.embox %[[VAL_7]] : (!fir.ref<i32>) -> !fir.box<i32>
// CHECK:    fir.store %[[VAL_42]] to %[[VAL_0]] : !fir.ref<!fir.box<i32>>
// CHECK:    %[[VAL_43:.*]] = fir.convert %[[VAL_22]] : (!fir.ref<!fir.type<_QM__fortran_builtinsT__builtin_prif_coarray_handle_type{info:!fir.type<_QM__fortran_builtinsT__builtin_c_ptr{__address:i64}>}>>) -> !fir.ref<none>
// CHECK:    %[[VAL_44:.*]] = fir.convert %[[VAL_0]] : (!fir.ref<!fir.box<i32>>) -> !fir.ptr<none>
// CHECK:    fir.call @_QMprifPprif_put(%[[VAL_2]], %[[VAL_43]], %[[VAL_3]], %[[VAL_44]], %[[VAL_4]], %[[VAL_23]], %[[VAL_24]], %[[VAL_24]]) : (!fir.ref<i32>, !fir.ref<none>, !fir.ref<i64>, !fir.ptr<none>, !fir.ref<i64>, !fir.ref<i32>, !fir.box<!fir.char<1,?>>, !fir.box<!fir.char<1,?>>) -> ()
// CHECK:  }
// CHECK:  return
