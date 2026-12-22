! Test that namelist I/O uses the threadprivate copies of the namelist objects.
! RUN: %flang_fc1 -fopenmp -emit-hlfir %s -o - | FileCheck %s

! CHECK-LABEL: func.func @_QPtp_saved
! CHECK:         omp.parallel {
! CHECK:           %[[TID_TP:.*]] = omp.threadprivate %{{.*}} : !fir.ref<i32> -> !fir.ref<i32>
! CHECK:           %[[TID:.*]]:2 = hlfir.declare %[[TID_TP]] uniq_name("_QFtp_savedEtid")
! CHECK:           %[[BLK_TP:.*]] = omp.threadprivate %{{.*}} : !fir.ref<!fir.array<4xi8>> -> !fir.ref<!fir.array<4xi8>>
! CHECK:           %[[C:.*]]:2 = hlfir.declare %{{.*}} storage(%[[BLK_TP]][0]) uniq_name("_QFtp_savedEc")
! CHECK:           %[[LIST:.*]] = fir.alloca !fir.array<2xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>
! CHECK:           %[[TID_BOX:.*]] = fir.embox %[[TID]]#0 : (!fir.ref<i32>) -> !fir.box<!fir.ptr<i32>>
! CHECK:           fir.store %[[TID_BOX]] to %[[TID_DESC:.*]] : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:           %[[TID_DESC_CVT:.*]] = fir.convert %[[TID_DESC]] : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> !fir.ref<!fir.box<none>>
! CHECK:           %[[LIST_V1:.*]] = fir.insert_value %{{.*}}, %[[TID_DESC_CVT]], [0 : index, 1 : index]
! CHECK:           %[[LIST_V2:.*]] = fir.insert_value %[[LIST_V1]], %{{.*}}, [1 : index, 0 : index]
! CHECK:           %[[C_BOX:.*]] = fir.embox %[[C]]#0 : (!fir.ref<i32>) -> !fir.box<!fir.ptr<i32>>
! CHECK:           fir.store %[[C_BOX]] to %[[C_DESC:.*]] : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:           %[[C_DESC_CVT:.*]] = fir.convert %[[C_DESC]] : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> !fir.ref<!fir.box<none>>
! CHECK:           %[[LIST_V3:.*]] = fir.insert_value %[[LIST_V2]], %[[C_DESC_CVT]], [1 : index, 1 : index]
! CHECK:           fir.store %[[LIST_V3]] to %[[LIST]]
! CHECK:           %[[GROUP:.*]] = fir.alloca tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<2xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>
! CHECK:           %[[GROUP_V1:.*]] = fir.insert_value %{{.*}}, %[[LIST]], [2 : index]
! CHECK:           %[[GROUP_V2:.*]] = fir.insert_value %[[GROUP_V1]], %{{.*}}, [3 : index]
! CHECK:           fir.store %[[GROUP_V2]] to %[[GROUP]]
! CHECK:           %[[GROUP_CVT:.*]] = fir.convert %[[GROUP]]
! CHECK:           fir.call @_FortranAioOutputNamelist(%{{.*}}, %[[GROUP_CVT]])
subroutine tp_saved()
  integer, save :: tid
  integer :: c
  common /blk/ c
  !$omp threadprivate(tid, /blk/)
  namelist /nml/ tid, c
  !$omp parallel
    tid = 1
    c = 2
    write(*, nml)
  !$omp end parallel
end subroutine

! A POINTER in a threadprivate COMMON block must not be read through the
! original COMMON block storage.

! CHECK-LABEL: func.func @_QPcommon_ptr
! CHECK:         omp.parallel {
! CHECK:           %[[BLK_TP:.*]] = omp.threadprivate %{{.*}} : !fir.ref<!fir.array<24xi8>> -> !fir.ref<!fir.array<24xi8>>
! CHECK:           %[[COORD:.*]] = fir.coordinate_of %[[BLK_TP]], %{{.*}}
! CHECK:           %[[CVT:.*]] = fir.convert %[[COORD]] : (!fir.ref<i8>) -> !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:           %[[P:.*]]:2 = hlfir.declare %[[CVT]] storage(%[[BLK_TP]][0]) {{.*}}uniq_name("_QFcommon_ptrEp")
! CHECK:           %[[LIST:.*]] = fir.alloca !fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>
! CHECK:           %[[BOX:.*]] = fir.load %[[P]]#0 : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:           %[[ADDR:.*]] = fir.box_addr %[[BOX]] : (!fir.box<!fir.ptr<i32>>) -> !fir.ptr<i32>
! CHECK:           %[[P_BOX:.*]] = fir.embox %[[ADDR]] : (!fir.ptr<i32>) -> !fir.box<!fir.ptr<i32>>
! CHECK:           fir.store %[[P_BOX]] to %[[P_DESC:.*]] : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:           %[[P_DESC_CVT:.*]] = fir.convert %[[P_DESC]] : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> !fir.ref<!fir.box<none>>
! CHECK:           %[[LIST_V1:.*]] = fir.insert_value %{{.*}}, %[[P_DESC_CVT]], [0 : index, 1 : index]
! CHECK:           fir.store %[[LIST_V1]] to %[[LIST]]
! CHECK:           %[[GROUP:.*]] = fir.alloca tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>
! CHECK:           %[[GROUP_V1:.*]] = fir.insert_value %{{.*}}, %[[LIST]], [2 : index]
! CHECK:           %[[GROUP_V2:.*]] = fir.insert_value %[[GROUP_V1]], %{{.*}}, [3 : index]
! CHECK:           fir.store %[[GROUP_V2]] to %[[GROUP]]
! CHECK:           %[[GROUP_CVT:.*]] = fir.convert %[[GROUP]]
! CHECK:           fir.call @_FortranAioOutputNamelist(%{{.*}}, %[[GROUP_CVT]])
subroutine common_ptr()
  integer, pointer :: p
  common /blk2/ p
  !$omp threadprivate(/blk2/)
  namelist /nml2/ p
  !$omp parallel
    allocate(p)
    p = 1
    write(*, nml2)
  !$omp end parallel
end subroutine

! Objects referenced only through the namelist group must also get their
! threadprivate copies inside the parallel region.

! CHECK-LABEL: func.func @_QPnamelist_only
! CHECK:         omp.parallel {
! CHECK:           %[[X_TP:.*]] = omp.threadprivate %{{.*}} : !fir.ref<i32> -> !fir.ref<i32>
! CHECK:           %[[X:.*]]:2 = hlfir.declare %[[X_TP]] uniq_name("_QFnamelist_onlyEx")
! CHECK:           %[[BLK_TP:.*]] = omp.threadprivate %{{.*}} : !fir.ref<!fir.array<4xi8>> -> !fir.ref<!fir.array<4xi8>>
! CHECK:           %[[Y:.*]]:2 = hlfir.declare %{{.*}} storage(%[[BLK_TP]][0]) uniq_name("_QFnamelist_onlyEy")
! CHECK:           %[[LIST:.*]] = fir.alloca !fir.array<2xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>
! CHECK:           %[[X_BOX:.*]] = fir.embox %[[X]]#0 : (!fir.ref<i32>) -> !fir.box<!fir.ptr<i32>>
! CHECK:           fir.store %[[X_BOX]] to %[[X_DESC:.*]] : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:           %[[X_DESC_CVT:.*]] = fir.convert %[[X_DESC]] : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> !fir.ref<!fir.box<none>>
! CHECK:           %[[LIST_V1:.*]] = fir.insert_value %{{.*}}, %[[X_DESC_CVT]], [0 : index, 1 : index]
! CHECK:           %[[LIST_V2:.*]] = fir.insert_value %[[LIST_V1]], %{{.*}}, [1 : index, 0 : index]
! CHECK:           %[[Y_BOX:.*]] = fir.embox %[[Y]]#0 : (!fir.ref<i32>) -> !fir.box<!fir.ptr<i32>>
! CHECK:           fir.store %[[Y_BOX]] to %[[Y_DESC:.*]] : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK:           %[[Y_DESC_CVT:.*]] = fir.convert %[[Y_DESC]] : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> !fir.ref<!fir.box<none>>
! CHECK:           %[[LIST_V3:.*]] = fir.insert_value %[[LIST_V2]], %[[Y_DESC_CVT]], [1 : index, 1 : index]
! CHECK:           fir.store %[[LIST_V3]] to %[[LIST]]
! CHECK:           %[[GROUP:.*]] = fir.alloca tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<2xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>
! CHECK:           %[[GROUP_V1:.*]] = fir.insert_value %{{.*}}, %[[LIST]], [2 : index]
! CHECK:           %[[GROUP_V2:.*]] = fir.insert_value %[[GROUP_V1]], %{{.*}}, [3 : index]
! CHECK:           fir.store %[[GROUP_V2]] to %[[GROUP]]
! CHECK:           %[[GROUP_CVT:.*]] = fir.convert %[[GROUP]]
! CHECK:           fir.call @_FortranAioOutputNamelist(%{{.*}}, %[[GROUP_CVT]])
subroutine namelist_only()
  integer, save :: x
  integer :: y
  common /blk3/ y
  !$omp threadprivate(x, /blk3/)
  namelist /nml3/ x, y
  !$omp parallel
    write(*, nml3)
  !$omp end parallel
end subroutine

! A threadprivate pointer within a module must also be threadprivatised properly.
! CHECK-LABEL: func.func @_QPmodule_pointer()
! CHECK: %[[P:.*]]:2 = hlfir.declare %[[P_ADDR:.*]] uniq_name("_QMpointer_stateEunique_name") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> (!fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.ref<!fir.box<!fir.ptr<i32>>>)
! CHECK: omp.parallel
! CHECK: %[[PRIVATE_ADDR:.*]] = omp.threadprivate %[[P]]#0 : !fir.ref<!fir.box<!fir.ptr<i32>>> -> !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK: %[[PRIVATE_P:.*]]:2 = hlfir.declare %[[PRIVATE_ADDR]] uniq_name("_QMpointer_stateEunique_name") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> (!fir.ref<!fir.box<!fir.ptr<i32>>>, !fir.ref<!fir.box<!fir.ptr<i32>>>)
! CHECK: omp.critical
! CHECK: %[[P_BOX:.*]] = fir.load %[[PRIVATE_P]]#0 : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK: %[[P_TARGET:.*]] = fir.box_addr %[[P_BOX]] : (!fir.box<!fir.ptr<i32>>) -> !fir.ptr<i32>
! CHECK: %[[P_REBOX:.*]] = fir.embox %[[P_TARGET]] : (!fir.ptr<i32>) -> !fir.box<!fir.ptr<i32>>
! CHECK: fir.store %[[P_REBOX]] to %[[BOX_ADDR:.*]] : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK: %[[BOX_REF:.*]] = fir.convert %[[BOX_ADDR]] : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> !fir.ref<!fir.box<none>>
! CHECK: %[[ITEMS:.*]] = fir.insert_value %[[ITEMS_INIT:.*]], %[[BOX_REF]], [0 : index, 1 : index] : (!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>, !fir.ref<!fir.box<none>>) -> !fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>
! CHECK: fir.store %[[ITEMS]] to %[[ITEMS_ADDR:.*]] : !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>
! CHECK: %[[NML_WITH_ITEMS:.*]] = fir.insert_value %[[NML_INIT:.*]], %[[ITEMS_ADDR]], [2 : index] : (tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>) -> tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>
! CHECK: %[[NML:.*]] = fir.insert_value %[[NML_WITH_ITEMS]], %[[NULL_PTR:.*]], [3 : index] : (tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>, !fir.ref<none>) -> tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>
! CHECK: fir.store %[[NML]] to %[[NML_ADDR:.*]] : !fir.ref<tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>>
! CHECK: %[[NML_REF:.*]] = fir.convert %[[NML_ADDR]] : (!fir.ref<tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>>) -> !fir.ref<tuple<>>
! CHECK: %[[RESULT:.*]] = fir.call @_FortranAioOutputNamelist(%[[IO_STATE:.*]], %[[NML_REF]]) fastmath<contract> : (!fir.ref<i8>, !fir.ref<tuple<>>) -> i1
! CHECK: return
module pointer_state
  integer, pointer :: unique_name
  !$omp threadprivate(unique_name)
  namelist /values/ unique_name
end module

subroutine module_pointer
  use pointer_state

  !$omp parallel num_threads(2)
    allocate(unique_name)
    unique_name = 1
    !$omp barrier
    !$omp critical
      write(*, nml=values)
    !$omp end critical
    !$omp barrier
    deallocate(unique_name)
  !$omp end parallel
end subroutine

! A namelist and a non-namelist variable with the same name must generate two separate
! threadprivate references.
! CHECK-LABEL: func.func @_QPduplicate_var()
! CHECK: %[[MODULE_X:.*]]:2 = hlfir.declare %[[MODULE_X_ADDR:.*]] uniq_name("_QMm1Ex") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK: %[[LOCAL_X:.*]]:2 = hlfir.declare %[[LOCAL_X_ADDR:.*]] uniq_name("_QFduplicate_varEx") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK: omp.parallel
! CHECK-DAG: %[[PRIVATE_MODULE_ADDR:.*]] = omp.threadprivate %[[MODULE_X]]#0 : !fir.ref<i32> -> !fir.ref<i32>
! CHECK-DAG: %[[PRIVATE_MODULE_X:.*]]:2 = hlfir.declare %[[PRIVATE_MODULE_ADDR]] uniq_name("_QMm1Ex") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK-DAG: %[[PRIVATE_LOCAL_ADDR:.*]] = omp.threadprivate %[[LOCAL_X]]#0 : !fir.ref<i32> -> !fir.ref<i32>
! CHECK-DAG: %[[PRIVATE_LOCAL_X:.*]]:2 = hlfir.declare %[[PRIVATE_LOCAL_ADDR]] uniq_name("_QFduplicate_varEx") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK: %[[X_BOX:.*]] = fir.embox %[[PRIVATE_MODULE_X]]#0 : (!fir.ref<i32>) -> !fir.box<!fir.ptr<i32>>
! CHECK: fir.store %[[X_BOX]] to %[[BOX_ADDR:.*]] : !fir.ref<!fir.box<!fir.ptr<i32>>>
! CHECK: %[[BOX_REF:.*]] = fir.convert %[[BOX_ADDR]] : (!fir.ref<!fir.box<!fir.ptr<i32>>>) -> !fir.ref<!fir.box<none>>
! CHECK: %[[ITEMS:.*]] = fir.insert_value %[[ITEMS_INIT:.*]], %[[BOX_REF]], [0 : index, 1 : index] : (!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>, !fir.ref<!fir.box<none>>) -> !fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>
! CHECK: fir.store %[[ITEMS]] to %[[ITEMS_ADDR:.*]] : !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>
! CHECK: %[[NML_WITH_ITEMS:.*]] = fir.insert_value %[[NML_INIT:.*]], %[[ITEMS_ADDR]], [2 : index] : (tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>) -> tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>
! CHECK: %[[NML:.*]] = fir.insert_value %[[NML_WITH_ITEMS]], %[[NULL_PTR:.*]], [3 : index] : (tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>, !fir.ref<none>) -> tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>
! CHECK: fir.store %[[NML]] to %[[NML_ADDR:.*]] : !fir.ref<tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>>
! CHECK: %[[NML_REF:.*]] = fir.convert %[[NML_ADDR]] : (!fir.ref<tuple<!fir.ref<i8>, i64, !fir.ref<!fir.array<1xtuple<!fir.ref<i8>, !fir.ref<!fir.box<none>>>>>, !fir.ref<none>>>) -> !fir.ref<tuple<>>
! CHECK: %[[RESULT:.*]] = fir.call @_FortranAioOutputNamelist(%[[IO_STATE:.*]], %[[NML_REF]]) fastmath<contract> : (!fir.ref<i8>, !fir.ref<tuple<>>) -> i1
! CHECK: %[[SEVEN:.*]] = arith.constant 7 : i32
! CHECK: hlfir.assign %[[SEVEN]] to %[[PRIVATE_LOCAL_X]]#0 : i32, !fir.ref<i32>
! CHECK: return
module m1
  integer :: x = 0
  !$omp threadprivate(x)
  namelist /n/ x
end module

subroutine duplicate_var
  use m1, only: n
  integer, save :: x = 0
  !$omp threadprivate(x)
  !$omp parallel
    write(*, nml=n)
    x = 7
  !$omp end parallel
end subroutine
