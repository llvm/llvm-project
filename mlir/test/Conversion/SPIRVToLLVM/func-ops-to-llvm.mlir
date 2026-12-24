// RUN: mlir-opt --convert-spirv-to-llvm %s | FileCheck %s
// RUN: mlir-opt --convert-spirv-to-llvm='allow-pattern-rollback=0' %s | FileCheck %s

//===----------------------------------------------------------------------===//
// spirv.Return
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @return
spirv.func @return() "None" {
  // CHECK: llvm.return
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.ReturnValue
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @return_value
spirv.func @return_value(%arg: i32) -> i32 "None" {
  // CHECK: llvm.return %{{.*}} : i32
  spirv.ReturnValue %arg : i32
}

//===----------------------------------------------------------------------===//
// spirv.func
//===----------------------------------------------------------------------===//

// CHECK-LABEL: llvm.func @none()
spirv.func @none() "None" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @inline() attributes {always_inline}
spirv.func @inline() "Inline" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @dont_inline() attributes {no_inline}
spirv.func @dont_inline() "DontInline" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @pure()
// CHECK-SAME: memory_effects = #llvm.memory_effects<other = read, argMem = read, inaccessibleMem = read, errnoMem = read, targetMem0 = read, targetMem1 = read>
spirv.func @pure() "Pure" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @const()
// CHECK-SAME: memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>
spirv.func @const() "Const" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @dont_inline_pure()
// CHECK-SAME: memory_effects = #llvm.memory_effects<other = read, argMem = read, inaccessibleMem = read, errnoMem = read, targetMem0 = read, targetMem1 = read>
// CHECK-SAME: no_inline
spirv.func @dont_inline_pure() "DontInline|Pure" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @inline_const()
// CHECK-SAME: always_inline
// CHECK-SAME: memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>
spirv.func @inline_const() "Inline|Const" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @pure_const()
// CHECK-SAME: memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>
spirv.func @pure_const() "Pure|Const" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @inline_dont_inline()
// CHECK-NOT: inline
// CHECK: llvm.return
spirv.func @inline_dont_inline() "Inline|DontInline" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @scalar_types(%arg0: i32, %arg1: i1, %arg2: f64, %arg3: f32)
spirv.func @scalar_types(%arg0: i32, %arg1: i1, %arg2: f64, %arg3: f32) "None" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @vector_types(%arg0: vector<2xi64>, %arg1: vector<2xi64>) -> vector<2xi64>
spirv.func @vector_types(%arg0: vector<2xi64>, %arg1: vector<2xi64>) -> vector<2xi64> "None" {
  %0 = spirv.IAdd %arg0, %arg1 : vector<2xi64>
  spirv.ReturnValue %0 : vector<2xi64>
}

//===----------------------------------------------------------------------===//
// spirv.FunctionCall
//===----------------------------------------------------------------------===//

// CHECK-LABEL: llvm.func @function_calls
// CHECK-SAME: %[[ARG0:.*]]: i32, %[[ARG1:.*]]: i1, %[[ARG2:.*]]: f64, %[[ARG3:.*]]: vector<2xi64>, %[[ARG4:.*]]: vector<2xf32>
spirv.func @function_calls(%arg0: i32, %arg1: i1, %arg2: f64, %arg3: vector<2xi64>, %arg4: vector<2xf32>) "None" {
  // CHECK: llvm.call @void_1() : () -> ()
  // CHECK: llvm.call @void_2(%[[ARG3]]) : (vector<2xi64>) -> ()
  // CHECK: llvm.call @value_scalar(%[[ARG0]], %[[ARG1]], %[[ARG2]]) : (i32, i1, f64) -> i32
  // CHECK: llvm.call @value_vector(%[[ARG3]], %[[ARG4]]) : (vector<2xi64>, vector<2xf32>) -> vector<2xf32>
  spirv.FunctionCall @void_1() : () -> ()
  spirv.FunctionCall @void_2(%arg3) : (vector<2xi64>) -> ()
  %0 = spirv.FunctionCall @value_scalar(%arg0, %arg1, %arg2) : (i32, i1, f64) -> i32
  %1 = spirv.FunctionCall @value_vector(%arg3, %arg4) : (vector<2xi64>, vector<2xf32>) -> vector<2xf32>
  spirv.Return
}

spirv.func @void_1() "None" {
  spirv.Return
}

spirv.func @void_2(%arg0: vector<2xi64>) "None" {
  spirv.Return
}

spirv.func @value_scalar(%arg0: i32, %arg1: i1, %arg2: f64) -> i32 "None" {
  spirv.ReturnValue %arg0: i32
}

spirv.func @value_vector(%arg0: vector<2xi64>, %arg1: vector<2xf32>) -> vector<2xf32> "None" {
  spirv.ReturnValue %arg1: vector<2xf32>
}

// CHECK-LABEL: llvm.func @llvm_intrinsic_calls
// CHECK-SAME: %[[ARG0:.*]]: i32, %[[PTR:.*]]: !llvm.ptr, %[[ARG2:.*]]: i8
spirv.func @llvm_intrinsic_calls(%arg0: i32, %ptr: !spirv.ptr<i8, Function>, %arg2: i8) -> i32 "None" {
  // CHECK: %[[TRUE:.*]] = llvm.mlir.constant(true) : i1
  // CHECK: %[[ID:.*]] = llvm.call_intrinsic "llvm.amdgcn.workitem.id.x"() : () -> i32
  // CHECK: %[[RES:.*]] = llvm.call_intrinsic "llvm.fshl.i32"(%[[ARG0]], %[[ARG0]], %[[ID]]) {relaxed_precision} : (i32, i32, i32) -> i32
  // CHECK: llvm.call_intrinsic "llvm.memset.p0i8.i32"(%[[PTR]], %[[ARG2]], %[[RES]], %[[TRUE]]) : (!llvm.ptr, i8, i32, i1) -> ()
  // CHECK: llvm.call @spirv.llvm_unknown() : () -> ()
  // CHECK: llvm.return %[[RES]] : i32
  %true = spirv.Constant true
  %id = spirv.FunctionCall @spirv.llvm_amdgcn_workitem_id_x() : () -> i32
  %res = spirv.FunctionCall @spirv.llvm_fshl_i32(%arg0, %arg0, %id) {relaxed_precision} : (i32, i32, i32) -> i32
  spirv.FunctionCall @spirv.llvm_memset_p0i8_i32.volatile(%ptr, %arg2, %res, %true) : (!spirv.ptr<i8, Function>, i8, i32, i1) -> ()
  spirv.FunctionCall @spirv.llvm_unknown() : () -> ()
  spirv.ReturnValue %res : i32
}

// CHECK-NOT: @spirv.llvm_amdgcn_workitem_id_x
spirv.func @spirv.llvm_amdgcn_workitem_id_x() -> i32 "None" attributes {
  linkage_attributes = #spirv.linkage_attributes<linkage_name = "spirv.llvm_amdgcn_workitem_id_x", linkage_type = <Import>>
}

// CHECK-NOT: @spirv.llvm_fshl_i32
spirv.func @spirv.llvm_fshl_i32(%arg0: i32, %arg1: i32, %arg2: i32) -> i32 "None" {
  spirv.ReturnValue %arg0 : i32
}

// CHECK-NOT: @spirv.llvm_memset
spirv.func @spirv.llvm_memset_p0i8_i32.volatile(%arg0: !spirv.ptr<i8, Function>, %arg1: i8, %arg2: i32, %arg3: i1) "None" {
  spirv.Return
}

// CHECK: llvm.func @spirv.llvm_unknown()
spirv.func @spirv.llvm_unknown() "None" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @llvm_intrinsic_struct_result
spirv.func @llvm_intrinsic_struct_result(%arg0: f32) -> !spirv.struct<(f32, i32)> "None" {
  // CHECK: llvm.call_intrinsic "llvm.frexp.f32.i32"(%{{.*}}) : (f32) -> !llvm.struct<(f32, i32)>
  %0 = spirv.FunctionCall @spirv.llvm_frexp_f32_i32(%arg0) : (f32) -> !spirv.struct<(f32, i32)>
  spirv.ReturnValue %0 : !spirv.struct<(f32, i32)>
}

// CHECK-NOT: @spirv.llvm_frexp_f32_i32
spirv.func @spirv.llvm_frexp_f32_i32(%arg0: f32) -> !spirv.struct<(f32, i32)> "None" attributes {
  linkage_attributes = #spirv.linkage_attributes<linkage_name = "spirv.llvm_frexp_f32_i32", linkage_type = <Import>>
}

// The operands were widened from i24, so llvm.fshl.i32 would be wrong.
// CHECK-LABEL: llvm.func @llvm_intrinsic_widened
spirv.func @llvm_intrinsic_widened(%arg0: i32, %arg1: vector<2xi32>) -> i32 "None" {
  // CHECK: llvm.call @spirv.llvm_fshl_i24(
  // CHECK: llvm.call @spirv.llvm_fshl_v2i24(
  %0 = spirv.FunctionCall @spirv.llvm_fshl_i24(%arg0, %arg0, %arg0) : (i32, i32, i32) -> i32
  %1 = spirv.FunctionCall @spirv.llvm_fshl_v2i24(%arg1, %arg1, %arg1) : (vector<2xi32>, vector<2xi32>, vector<2xi32>) -> vector<2xi32>
  spirv.ReturnValue %0 : i32
}

// CHECK: llvm.func @spirv.llvm_fshl_i24(
spirv.func @spirv.llvm_fshl_i24(%arg0: i32, %arg1: i32, %arg2: i32) -> i32 "None" {
  spirv.ReturnValue %arg0 : i32
}

// CHECK: llvm.func @spirv.llvm_fshl_v2i24(
spirv.func @spirv.llvm_fshl_v2i24(%arg0: vector<2xi32>, %arg1: vector<2xi32>, %arg2: vector<2xi32>) -> vector<2xi32> "None" {
  spirv.ReturnValue %arg0 : vector<2xi32>
}

// CHECK-LABEL: llvm.func @llvm_intrinsic_function_pointer
spirv.func @llvm_intrinsic_function_pointer(%arg0: i32) -> !spirv.ptr<(i32) -> i32, CodeSectionINTEL> "None" {
  // CHECK: llvm.mlir.addressof @spirv.llvm_bswap_i32 : !llvm.ptr
  // CHECK: llvm.call_intrinsic "llvm.bswap.i32"
  %0 = spirv.INTEL.ConstantFunctionPointer @spirv.llvm_bswap_i32 : !spirv.ptr<(i32) -> i32, CodeSectionINTEL>
  %1 = spirv.FunctionCall @spirv.llvm_bswap_i32(%arg0) : (i32) -> i32
  spirv.ReturnValue %0 : !spirv.ptr<(i32) -> i32, CodeSectionINTEL>
}

// CHECK: llvm.func @spirv.llvm_bswap_i32(
spirv.func @spirv.llvm_bswap_i32(%arg0: i32) -> i32 "None" {
  spirv.ReturnValue %arg0 : i32
}

//===----------------------------------------------------------------------===//
// spirv.INTEL.ConstantFunctionPointer
//===----------------------------------------------------------------------===//

// CHECK-LABEL: llvm.func @constant_function_pointer
spirv.func @constant_function_pointer() -> !spirv.ptr<(i32, i1, f64) -> i32, CodeSectionINTEL> "None" {
  // CHECK: %[[FP:.*]] = llvm.mlir.addressof @value_scalar : !llvm.ptr
  // CHECK: llvm.return %[[FP]] : !llvm.ptr
  %0 = spirv.INTEL.ConstantFunctionPointer @value_scalar : !spirv.ptr<(i32, i1, f64) -> i32, CodeSectionINTEL>
  spirv.ReturnValue %0 : !spirv.ptr<(i32, i1, f64) -> i32, CodeSectionINTEL>
}

//===----------------------------------------------------------------------===//
// spirv.INTEL.FunctionPointerCall
//===----------------------------------------------------------------------===//

// CHECK-LABEL: llvm.func @function_pointer_calls
// CHECK-SAME: %[[FP:.*]]: !llvm.ptr, %[[VFP:.*]]: !llvm.ptr, %[[ARG0:.*]]: i32, %[[ARG1:.*]]: i1, %[[ARG2:.*]]: f64
spirv.func @function_pointer_calls(%fp: !spirv.ptr<(i32, i1, f64) -> i32, CodeSectionINTEL>, %vfp: !spirv.ptr<() -> (), CodeSectionINTEL>, %arg0: i32, %arg1: i1, %arg2: f64) -> i32 "None" {
  // CHECK: llvm.call %[[VFP]]() : !llvm.ptr, () -> ()
  // CHECK: %[[RES:.*]] = llvm.call %[[FP]](%[[ARG0]], %[[ARG1]], %[[ARG2]]) : !llvm.ptr, (i32, i1, f64) -> i32
  // CHECK: llvm.return %[[RES]] : i32
  spirv.INTEL.FunctionPointerCall %vfp() : !spirv.ptr<() -> (), CodeSectionINTEL>, () -> ()
  %0 = spirv.INTEL.FunctionPointerCall %fp(%arg0, %arg1, %arg2) : !spirv.ptr<(i32, i1, f64) -> i32, CodeSectionINTEL>, (i32, i1, f64) -> i32
  spirv.ReturnValue %0 : i32
}
