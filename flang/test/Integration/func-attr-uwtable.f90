!===----------------------------------------------------------------------===!
! This directory can be used to add Integration tests involving multiple
! stages of the compiler (for eg. from Fortran to LLVM IR). It should not
! contain executable tests. We should only add tests here sparingly and only
! if there is no other way to test. Repeat this message in each test that is
! added to this directory and sub-directories.
!===----------------------------------------------------------------------===!

! Test that -funwind-tables=<level> sets the uwtable attribute on function
! definitions and the uwtable module flag. The module flag is set on the LLVM
! module and the attribute is added during code generation, so -emit-hlfir and
! -emit-fir cannot observe them.

! RUN: %flang_fc1 -emit-llvm -funwind-tables=2 -o - %s | FileCheck %s --check-prefix=ASYNC
! RUN: %flang_fc1 -emit-llvm -funwind-tables=1 -o - %s | FileCheck %s --check-prefix=SYNC
! RUN: %flang_fc1 -emit-llvm -funwind-tables=0 -o - %s | FileCheck %s --check-prefix=NONE
! RUN: %flang_fc1 -emit-llvm -o - %s | FileCheck %s --check-prefix=NONE
! RUN: not %flang_fc1 -emit-llvm -funwind-tables=3 -o - %s 2>&1 | FileCheck %s --check-prefix=INVALID

! As in clang, only definitions get uwtable: the declaration of ext has no
! attributes. Other attributes can follow uwtable, but the ASYNC check must
! still reject uwtable(sync).
! ASYNC: define void @func_() #[[ATTRS:[0-9]+]]
! ASYNC: declare void @ext_(){{$}}
! ASYNC: attributes #[[ATTRS]] = { {{.*}}uwtable{{( .*)?}} }
! ASYNC: !{i32 7, !"uwtable", i32 2}

! SYNC: define void @func_() #[[ATTRS:[0-9]+]]
! SYNC: declare void @ext_(){{$}}
! SYNC: attributes #[[ATTRS]] = { {{.*}}uwtable(sync){{.*}} }
! SYNC: !{i32 7, !"uwtable", i32 1}

! NONE: define void @func_()
! NONE-NOT: uwtable

! INVALID: error: invalid value '3' in '-funwind-tables=3'

subroutine func
  call ext()
end subroutine func
