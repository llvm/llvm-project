// Test that tco upgrades an incoming llvm.data_layout to a DLTI
// specification. This tests a data layout where
// i64 would be 128 bit aligned.
// RUN: tco -emit-fir %s | FileCheck %s --implicit-check-not=llvm.data_layout

module attributes {llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:128-i128:128-f80:128-n8:16:32:64-S128"} {
}
// CHECK: module attributes {
// CHECK-SAME: dlti.dl_spec = #dlti.dl_spec<
// ...
// CHECK-SAME:    i64 = dense<128> : vector<2xi64>,
// ...
