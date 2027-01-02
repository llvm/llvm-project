// RUN: mlir-opt %s -allow-unregistered-dialect -mlir-print-stable-ssa-ids > %t
// RUN: mlir-opt %s -allow-unregistered-dialect -mlir-print-stable-ssa-ids | diff %t -
// RUN: mlir-opt %t -allow-unregistered-dialect -mlir-print-stable-ssa-ids | diff %t -
// RUN: FileCheck %s < %t

// CHECK: %[[A:v[0-9a-f]+]] = "test.a"() : () -> i32
// CHECK: %[[A]]_0 = "test.a"() : () -> i32
// CHECK: %[[B:v[0-9a-f]+]]:2 = "test.b"(%[[A]]) : (i32) -> (i32, i64)
// CHECK: "test.use"(%[[A]]_0, %[[B]]#0, %[[B]]#1) : (i32, i32, i64) -> ()
%a = "test.a"() : () -> i32
%a2 = "test.a"() : () -> i32 loc("different-location")
%b:2 = "test.b"(%a) : (i32) -> (i32, i64)
"test.use"(%a2, %b#0, %b#1) : (i32, i32, i64) -> ()
