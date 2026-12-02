! RUN: %flang_fc1 -emit-fir -fcoarray %s -o - 2>&1 | FileCheck %s
! Using emit-fir here to get the output after the hlfir.designate conversion performed by MIFAccessOpConversion.

subroutine query_with_coindex(k)
  use iso_fortran_env, only: event_type
  type(event_type), save :: ev[*]
  integer, save :: count[*]
  integer :: i
  
  call event_query(ev, count[i])
end subroutine

! CHECK-LABEL: func.func @_QPquery_with_coindex(
! CHECK-SAME:  %[[ARG0:[^:]+]]: !fir.ref<i32> {fir.bindc_name = "k"}
! CHECK:       %[[VAL_0:.*]] = fir.alloca i32 <{bindc_name = ".tmp"}>
! CHECK:       %[[VAL_1:.*]] = fir.dummy_scope : !fir.dscope
! CHECK:       %[[VAL_2:.*]] = fir.address_of(@_QFquery_with_coindexEcount) : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:       %[[VAL_3:.*]] = fir.declare %[[VAL_2]] uniq_name("_QFquery_with_coindexEcount") : (!fir.ref<!fir.box<!fir.heap<i32>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:       %[[VAL_4:.*]] = fir.address_of(@_QFquery_with_coindexEev) : !fir.ref<!fir.box<!fir.heap<!fir.type{{.*}}>, corank:1>>
! CHECK:       %[[VAL_5:.*]] = fir.declare %[[VAL_4]] uniq_name("_QFquery_with_coindexEev") : (!fir.ref<!fir.box<!fir.heap<!fir.type{{.*}}>, corank:1>>) -> !fir.ref<!fir.box<!fir.heap<!fir.type{{.*}}>, corank:1>>
! CHECK:       %[[VAL_6:.*]] = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFquery_with_coindexEi"}>
! CHECK:       %[[VAL_7:.*]] = fir.declare %[[VAL_6]] uniq_name("_QFquery_with_coindexEi") : (!fir.ref<i32>) -> !fir.ref<i32>
! CHECK:       %[[VAL_8:.*]] = fir.declare %[[ARG0]] dummy_scope %[[VAL_1]] arg 1 uniq_name("_QFquery_with_coindexEk") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
! CHECK:       %[[VAL_9:.*]] = fir.load %[[VAL_3]] : !fir.ref<!fir.box<!fir.heap<i32>, corank:1>>
! CHECK:       %[[VAL_10:.*]] = fir.box_addr %[[VAL_9]] : (!fir.box<!fir.heap<i32>, corank:1>) -> !fir.heap<i32>
! CHECK:       %[[VAL_11:.*]] = fir.load %[[VAL_7]] : !fir.ref<i32>
! CHECK:       %[[VAL_12:.*]] = fir.convert %[[VAL_11]] : (i32) -> i64
! CHECK:       %[[VAL_13:.*]] = fir.load %[[VAL_5]] : !fir.ref<!fir.box<!fir.heap<!fir.type{{.*}}>, corank:1>>
! CHECK:       %[[VAL_14:.*]] = fir.box_addr %[[VAL_13]] : (!fir.box<!fir.heap<!fir.type{{.*}}>, corank:1>) -> !fir.heap<!fir.type{{.*}}>
! CHECK:       %[[VAL_15:.*]] = mif.event_query %[[VAL_14]] : (!fir.heap<!fir.type{{.*}}>) -> i32
! CHECK:       %[[VAL_16:.*]] = fir.declare %[[VAL_0]] uniq_name(".tmp") : (!fir.ref<i32>) -> !fir.ref<i32>
! CHECK:       fir.store %[[VAL_15]] to %[[VAL_16]] : !fir.ref<i32>
! CHECK:       mif.put_coarray from %[[VAL_16]] to %[[VAL_10]][%[[VAL_12]]] : (!fir.heap<i32>, i64, !fir.ref<i32>) -> ()
! CHECK:       return
