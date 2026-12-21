! Test that the LLVM module's source file name is the input file, not the
! generic "FIRModule" shared by every Flang module.

! RUN: %flang_fc1 -emit-llvm %s -o - | FileCheck %s
! RUN: cat %s | %flang_fc1 -x f95 -emit-llvm -o - - | FileCheck %s --check-prefix=STDIN

! CHECK: ; ModuleID = '{{.*}}source-filename.f90'
! CHECK: source_filename = "{{.*}}source-filename.f90"

! STDIN: ; ModuleID = '-'
! STDIN: source_filename = "-"

program main
  implicit none
  integer :: i
  i = 1
  print *, i
end program main
