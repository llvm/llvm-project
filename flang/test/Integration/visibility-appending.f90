! This directory can be used to add Integration tests involving multiple stages
! of the compiler (for eg. from Fortran to LLVM IR). It should not contain
! executable tests. We should only add tests here sparingly and only if there is
! no other way to test. Repeat this message in each test that is added to this
! directory and sub-directories.

! This test checks LLVM IR because -fvisibility= is applied after MLIR is
! translated to LLVM IR; no earlier stage shows the visibility.
! Appending-linkage globals such as @llvm.global_ctors must keep default
! visibility so LTO can merge them across translation units.

! RUN: %flang_fc1 -emit-llvm -fcoarray -fvisibility=hidden %s -o - | FileCheck %s -DVIS=hidden
! RUN: %flang_fc1 -emit-llvm -fcoarray -fvisibility=protected %s -o - | FileCheck %s -DVIS=protected

! CHECK-DAG: @llvm.global_ctors = appending global
! CHECK-DAG: define [[VIS]] void @work_(

subroutine work()
  integer, save :: counter[*]
  counter = 1
end subroutine
