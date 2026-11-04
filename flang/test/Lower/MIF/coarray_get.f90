! RUN: %flang_fc1 -emit-fir -fcoarray %s -o - | FileCheck %s

! CHECK-LABEL: func.func @_QPtest_coarray_get_scalar
subroutine test_coarray_get_scalar
  real, save :: a[*]
  real :: b
  b = 2
  b = a[2]
  ! CHECK:  %[[VAL_0:.*]] = arith.constant 2.000000e+00 : f32
  ! CHECK:  %[[VAL_1:.*]] = arith.constant 2 : i64
  ! CHECK:  %[[VAL_2:.*]] = fir.alloca f32 <{bindc_name = ".tmp"}>
  ! CHECK:  %[[VAL_3:.*]] = fir.dummy_scope : !fir.dscope
  ! CHECK:  %[[VAL_4:.*]] = fir.address_of(@_QFtest_coarray_get_scalarEa) : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  ! CHECK:  %[[VAL_5:.*]] = fir.declare %[[VAL_4]] uniq_name("_QFtest_coarray_get_scalarEa") : (!fir.ref<!fir.box<!fir.heap<f32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  ! CHECK:  %[[VAL_6:.*]] = fir.alloca f32 <{bindc_name = "b", uniq_name = "_QFtest_coarray_get_scalarEb"}>
  ! CHECK:  %[[VAL_7:.*]] = fir.declare %[[VAL_6]] uniq_name("_QFtest_coarray_get_scalarEb") : (!fir.ref<f32>) -> !fir.ref<f32>
  ! CHECK:  fir.store %[[VAL_0]] to %[[VAL_7]] : !fir.ref<f32>
  ! CHECK:  %[[VAL_8:.*]] = fir.load %[[VAL_5]] : !fir.ref<!fir.box<!fir.heap<f32>, corank:1>>
  ! CHECK:  %[[VAL_9:.*]] = fir.box_addr %[[VAL_8]] : (!fir.box<!fir.heap<f32>, corank:1>) -> !fir.heap<f32>
  ! CHECK:  %[[VAL_10:.*]] = fir.declare %[[VAL_2]] uniq_name(".tmp") : (!fir.ref<f32>) -> !fir.ref<f32>
  ! CHECK:  mif.get_coarray from %[[VAL_9]][%[[VAL_1]]] to %[[VAL_10]] : (!fir.heap<f32>, i64, !fir.ref<f32>) -> ()
  ! CHECK:  %[[VAL_11:.*]] = fir.load %[[VAL_10]] : !fir.ref<f32>
  ! CHECK:  fir.store %[[VAL_11]] to %[[VAL_7]] : !fir.ref<f32>
end subroutine

! CHECK-LABEL: func.func @_QPtest_coarray_get_array
subroutine test_coarray_get_array
  integer :: me
  integer, save :: a(3,4)[*], b(3,4)
  
  me = this_image()
  if (me == 1) then
    a = reshape([4, 2, 7, 1, 2, 4, 5, 23, 25, 78, 54, 63], [3,4])
  else
    b = a(:,:)[1]
  endif
  ! CHECK:  %[[VAL_0:.*]] = fir.alloca !fir.box<!fir.array<3x4xi32>>
  ! CHECK:  %[[VAL_1:.*]] = fir.alloca !fir.box<!fir.array<3x4xi32>>
  ! CHECK:  %[[VAL_2:.*]] = arith.constant 1 : index
  ! CHECK:  %[[VAL_3:.*]] = arith.constant 0 : index
  ! CHECK:  %[[VAL_4:.*]] = arith.constant 1 : i64
  ! CHECK:  %[[VAL_5:.*]] = arith.constant 1 : i32
  ! CHECK:  %[[VAL_6:.*]] = arith.constant 4 : index
  ! CHECK:  %[[VAL_7:.*]] = arith.constant 3 : index
  ! CHECK:  %[[VAL_8:.*]] = fir.dummy_scope : !fir.dscope
  ! CHECK:  %[[VAL_9:.*]] = fir.address_of(@_QFtest_coarray_get_arrayEa) : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
  ! CHECK:  %[[VAL_10:.*]] = fir.declare %[[VAL_9]] uniq_name("_QFtest_coarray_get_arrayEa") : (!fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
  ! CHECK:  %[[VAL_11:.*]] = fir.address_of(@_QFtest_coarray_get_arrayEb) : !fir.ref<!fir.array<3x4xi32>>
  ! CHECK:  %[[VAL_12:.*]] = fir.shape %[[VAL_7]], %[[VAL_6]] : (index, index) -> !fir.shape<2>
  ! CHECK:  %[[VAL_13:.*]] = fir.declare %[[VAL_11]](%[[VAL_12]]) uniq_name("_QFtest_coarray_get_arrayEb") : (!fir.ref<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.ref<!fir.array<3x4xi32>>
  ! CHECK:  %[[VAL_14:.*]] = fir.alloca i32 <{bindc_name = "me", uniq_name = "_QFtest_coarray_get_arrayEme"}>
  ! CHECK:  %[[VAL_15:.*]] = fir.declare %[[VAL_14]] uniq_name("_QFtest_coarray_get_arrayEme") : (!fir.ref<i32>) -> !fir.ref<i32>
  ! CHECK:  %[[VAL_16:.*]] = mif.this_image : () -> i32
  ! CHECK:  fir.store %[[VAL_16]] to %[[VAL_15]] : !fir.ref<i32>
  ! CHECK:  %[[VAL_17:.*]] = fir.load %[[VAL_15]] : !fir.ref<i32>
  ! CHECK:  %[[VAL_18:.*]] = arith.cmpi eq, %[[VAL_17]], %[[VAL_5]] : i32
  ! CHECK:  fir.if %[[VAL_18]] {
  !           .... 
  ! CHECK:    fir.call @_FortranAAssignSimple(%[[VAL_55:.*]], %[[VAL_56:.*]], %[[VAL_57:.*]], %[[VAL_54:.*]]) : (!fir.ref<!fir.box<none>>, !fir.box<none>, !fir.ref<i8>, i32) -> ()
  ! CHECK:  } else {
  ! CHECK:    %[[VAL_19:.*]] = fir.load %[[VAL_10]] : !fir.ref<!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>>
  ! CHECK:    %[[VAL_20:.*]]:3 = fir.box_dims %[[VAL_19]], %[[VAL_3]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
  ! CHECK:    %[[VAL_21:.*]]:3 = fir.box_dims %[[VAL_19]], %[[VAL_2]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
  ! CHECK:    %[[VAL_22:.*]]:3 = fir.box_dims %[[VAL_19]], %[[VAL_3]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
  ! CHECK:    %[[VAL_23:.*]] = arith.addi %[[VAL_20]]#0, %[[VAL_22]]#1 : index
  ! CHECK:    %[[VAL_24:.*]] = arith.subi %[[VAL_23]], %[[VAL_2]] : index
  ! CHECK:    %[[VAL_25:.*]]:3 = fir.box_dims %[[VAL_19]], %[[VAL_2]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, index) -> (index, index, index)
  ! CHECK:    %[[VAL_26:.*]] = arith.addi %[[VAL_21]]#0, %[[VAL_25]]#1 : index
  ! CHECK:    %[[VAL_27:.*]] = arith.subi %[[VAL_26]], %[[VAL_2]] : index
  ! CHECK:    %[[VAL_28:.*]] = fir.shape %[[VAL_7]], %[[VAL_6]] : (index, index) -> !fir.shape<2>
  ! CHECK:    %[[VAL_29:.*]] = fir.slice %[[VAL_20]]#0, %[[VAL_24]], %[[VAL_2]], %[[VAL_21]]#0, %[[VAL_27]], %[[VAL_2]] : (index, index, index, index, index, index) -> !fir.slice<2>
  ! CHECK:    %[[VAL_30:.*]] = fir.rebox %[[VAL_19]] [%[[VAL_29]]] : (!fir.box<!fir.heap<!fir.array<3x4xi32>>, corank:1>, !fir.slice<2>) -> !fir.box<!fir.array<3x4xi32>>
  ! CHECK:    %[[VAL_31:.*]] = fir.allocmem !fir.array<3x4xi32> <{bindc_name = ".tmp", uniq_name = ""}>
  ! CHECK:    %[[VAL_32:.*]] = fir.declare %[[VAL_31]](%[[VAL_28]]) uniq_name(".tmp") : (!fir.heap<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.heap<!fir.array<3x4xi32>>
  ! CHECK:    mif.get_coarray from %[[VAL_30]][%[[VAL_4]]] to %[[VAL_32]] : (!fir.box<!fir.array<3x4xi32>>, i64, !fir.heap<!fir.array<3x4xi32>>) -> ()
  ! CHECK:    %[[VAL_33:.*]] = fir.shape %[[VAL_7]], %[[VAL_6]] : (index, index) -> !fir.shape<2>
  ! CHECK:    %[[VAL_34:.*]] = fir.embox %[[VAL_32]](%[[VAL_33]]) : (!fir.heap<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x4xi32>>
  ! CHECK:    %[[VAL_58:.*]] = fir.shape %[[VAL_7]], %[[VAL_6]] : (index, index) -> !fir.shape<2>
  ! CHECK:    %[[VAL_59:.*]] = fir.embox %[[VAL_13]](%[[VAL_58]]) : (!fir.ref<!fir.array<3x4xi32>>, !fir.shape<2>) -> !fir.box<!fir.array<3x4xi32>>
  ! CHECK:    fir.store %[[VAL_59]] to %[[VAL_0]] : !fir.ref<!fir.box<!fir.array<3x4xi32>>>
  ! CHECK:    %[[VAL_60:.*]] = fir.address_of(@_QQ{{.*}}) : !fir.ref<!fir.char<1,86>>
  ! CHECK:    %[[VAL_61:.*]] = arith.constant 86 : index
  ! CHECK:    %[[VAL_62:.*]] = arith.constant 35 : i32
  ! CHECK:    %[[VAL_63:.*]] = fir.convert %[[VAL_0]] : (!fir.ref<!fir.box<!fir.array<3x4xi32>>>) -> !fir.ref<!fir.box<none>>
  ! CHECK:    %[[VAL_64:.*]] = fir.convert %[[VAL_34]] : (!fir.box<!fir.array<3x4xi32>>) -> !fir.box<none>
  ! CHECK:    %[[VAL_65:.*]] = fir.convert %[[VAL_60]] : (!fir.ref<!fir.char<1,86>>) -> !fir.ref<i8>
  ! CHECK:    fir.call @_FortranAAssignSimple(%[[VAL_63]], %[[VAL_64]], %[[VAL_65]], %[[VAL_62]]) : (!fir.ref<!fir.box<none>>, !fir.box<none>, !fir.ref<i8>, i32) -> ()
  ! CHECK:  }
  ! CHECK:  return
end subroutine
