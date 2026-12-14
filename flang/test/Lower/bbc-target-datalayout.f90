! Test bbc target override.
! REQUIRES: x86-registered-target
! RUN: bbc %s -target x86_64-unknown-linux-gnu -o - | FileCheck %s --implicit-check-not=llvm.data_layout
subroutine test
end subroutine

! CHECK: module attributes {
! CHECK-SAME: dlti.dl_spec = #dlti.dl_spec<
! CHECK-SAME: !llvm.ptr<270> = dense<32> : vector<4xi64>
! CHECK-SAME: llvm.target_triple = "x86_64-unknown-linux-gnu"
