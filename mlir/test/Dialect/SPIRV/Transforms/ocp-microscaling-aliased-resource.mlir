// RUN: mlir-opt --split-input-file --spirv-unify-aliased-resource %s | FileCheck %s

// MXINT8 resources must be left alone until the unification patterns support
// fixed-point elements. In particular, querying their bit width must not crash.
// CHECK-LABEL: spirv.module
// CHECK: spirv.GlobalVariable @mx bind(0, 1) {aliased}
// CHECK: spirv.GlobalVariable @plain bind(0, 1) {aliased}
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @mx bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<mxi8, stride=1> [0])>, StorageBuffer>
  spirv.GlobalVariable @plain bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i8, stride=1> [0])>, StorageBuffer>
}

// -----

// Check even-sized vectors, which take a different bit width computation path.
// CHECK-LABEL: spirv.module
// CHECK: spirv.GlobalVariable @plain bind(0, 1) {aliased}
// CHECK: spirv.GlobalVariable @mx_vector bind(0, 1) {aliased}
spirv.module Logical GLSL450 {
  spirv.GlobalVariable @plain bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<i8, stride=1> [0])>, StorageBuffer>
  spirv.GlobalVariable @mx_vector bind(0, 1) {aliased} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xmxi8>, stride=2> [0])>, StorageBuffer>
}
