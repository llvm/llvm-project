! Test that -funwind-tables=<level> sets the uwtable attribute on function
! definitions and the uwtable module flag.

! RUN: %flang_fc1 -emit-llvm -funwind-tables=2 -o - %s | FileCheck %s --check-prefix=ASYNC
! RUN: %flang_fc1 -emit-llvm -funwind-tables=1 -o - %s | FileCheck %s --check-prefix=SYNC
! RUN: %flang_fc1 -emit-llvm -funwind-tables=0 -o - %s | FileCheck %s --check-prefix=NONE --implicit-check-not=uwtable
! RUN: %flang_fc1 -emit-llvm -o - %s | FileCheck %s --check-prefix=NONE --implicit-check-not=uwtable
! RUN: not %flang_fc1 -emit-llvm -funwind-tables=3 -o - %s 2>&1 | FileCheck %s --check-prefix=INVALID

! ASYNC: define void @func_() #[[ATTRS:[0-9]+]]
! ASYNC: declare void @ext_(){{$}}
! ASYNC: attributes #[[ATTRS]] = { {{.*}}uwtable }
! ASYNC: !{i32 7, !"uwtable", i32 2}

! SYNC: define void @func_() #[[ATTRS:[0-9]+]]
! SYNC: declare void @ext_(){{$}}
! SYNC: attributes #[[ATTRS]] = { {{.*}}uwtable(sync) }
! SYNC: !{i32 7, !"uwtable", i32 1}

! NONE: define void @func_()

! INVALID: error: invalid value '3' in '-funwind-tables=3'

subroutine func
  call ext()
end subroutine func
