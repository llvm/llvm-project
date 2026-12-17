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
