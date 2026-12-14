! RUN: %flang_fc1 -emit-hlfir -fcoarray %s -o - | FileCheck %s --check-prefixes=COARRAY-HLFIR,COARRAY
! RUN: %flang_fc1 -emit-fir -fcoarray %s -o - | FileCheck %s --check-prefixes=COARRAY-FIR,COARRAY
! RUN: not %flang_fc1 -emit-hlfir %s 2>&1 | FileCheck %s --check-prefixes=NOCOARRAY

! NOCOARRAY: Not yet implemented: Multi-image features are experimental and are disabled by default, use '-fcoarray' to enable.

! Test to check that hlfir.designate has `no_implit_get` attribute and that it has not been converted to `mif.get_coarray`
program event_no_get 
  use iso_fortran_env, only: event_type
  implicit none

  type(event_type) :: test_event[*]

  event post (test_event[1])
end program

! COARRAY-LABEL: func.func @_QQmain()

! COARRAY:  %[[VAL_0:.*]] = fir.alloca !fir.array<0xi64>
! COARRAY:  %[[VAL_1:.*]] = fir.alloca !fir.array<1xi64>
! COARRAY:  %[[VAL_2:.*]] = fir.dummy_scope : !fir.dscope
! COARRAY:  %[[VAL_3:.*]] = fir.address_of(@_QFEtest_event) : !fir.ref<!fir.box<!fir.heap<!fir.type<_QM__fortran_builtinsT__builtin_event_type{{.*}}>>, corank:1>>
! COARRAY:  %[[VAL_4:.*]] = fir.coordinate_of %[[VAL_1]], %[[C0:.*]] : (!fir.ref<!fir.array<1xi64>>, index) -> !fir.ref<i64>
! COARRAY:  fir.store %[[C1_I64:.*]] to %[[VAL_4]] : !fir.ref<i64>
! COARRAY:  %[[VAL_5:.*]] = fir.embox %[[VAL_1]] : (!fir.ref<!fir.array<1xi64>>) -> !fir.box<!fir.array<1xi64>>
! COARRAY:  %[[VAL_6:.*]] = fir.embox %[[VAL_0]] : (!fir.ref<!fir.array<0xi64>>) -> !fir.box<!fir.array<0xi64>>
! COARRAY:  mif.alloc_coarray %[[VAL_3]] lcobounds %[[VAL_5]] ucobounds %[[VAL_6]] uniq_name("_QFEtest_event") : {{.*}} -> ()
! COARRAY-HLFIR:  %[[VAL_7:.*]]:2 = hlfir.declare %[[VAL_3]] uniq_name("_QFEtest_event") : {{.*}}
! COARRAY-HLFIR:  %[[VAL_8:.*]] = fir.load %[[VAL_7]]#0 : {{.*}}
! COARRAY-FIR:    %[[VAL_7:.*]] = fir.declare %[[VAL_3]] uniq_name("_QFEtest_event") : {{.*}}
! COARRAY-FIR:    %[[VAL_8:.*]] = fir.load %[[VAL_7]] : {{.*}}
! COARRAY:  %[[VAL_9:.*]] = fir.box_addr %[[VAL_8]] : {{.*}}
! COARRAY-HLFIR:  %[[VAL_10:.*]] = hlfir.designate %[[VAL_9]] [%[[C1_I64:.*]]]  {mif.no_implicit_get} : {{.*}}
! COARRAY-FIR-NOT: mif.get_coarray
! COARRAY-FIR:    %[[VAL_10:.*]] = fir.convert %[[VAL_9]] : {{.*}}
! COARRAY:  %[[VAL_11:.*]] = fir.embox %[[VAL_10]] : {{.*}}
! COARRAY:  mif.event_post %[[VAL_11]][%[[C1_I64:.*]]] : {{.*}} -> ()
! COARRAY:  return


