// RUN: mlir-opt --convert-spirv-to-llvm %s | FileCheck %s
// RUN: mlir-opt --convert-spirv-to-llvm='allow-pattern-rollback=0' %s | FileCheck %s
// RUN: mlir-opt --convert-spirv-to-llvm='client-api=OpenCL' %s | FileCheck %s --check-prefix=OPENCL
// RUN: mlir-opt --convert-spirv-to-llvm='client-api=OpenCL allow-pattern-rollback=0' %s | FileCheck %s --check-prefix=OPENCL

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
// OPENCL-LABEL: llvm.func spir_funccc @function_calls
// CHECK-SAME: %[[ARG0:.*]]: i32, %[[ARG1:.*]]: i1, %[[ARG2:.*]]: f64, %[[ARG3:.*]]: vector<2xi64>, %[[ARG4:.*]]: vector<2xf32>
spirv.func @function_calls(%arg0: i32, %arg1: i1, %arg2: f64, %arg3: vector<2xi64>, %arg4: vector<2xf32>) "None" {
  // CHECK: llvm.call @void_1() : () -> ()
  // CHECK: llvm.call @void_2(%[[ARG3]]) : (vector<2xi64>) -> ()
  // CHECK: llvm.call @value_scalar(%[[ARG0]], %[[ARG1]], %[[ARG2]]) : (i32, i1, f64) -> i32
  // CHECK: llvm.call @value_vector(%[[ARG3]], %[[ARG4]]) : (vector<2xi64>, vector<2xf32>) -> vector<2xf32>
  // OPENCL: llvm.call spir_funccc @void_1() : () -> ()
  // OPENCL: llvm.call spir_funccc @value_scalar(%{{.*}}) : (i32, i1, f64) -> i32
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
// OPENCL-LABEL: llvm.func spir_funccc @function_pointer_calls
// CHECK-SAME: %[[FP:.*]]: !llvm.ptr, %[[VFP:.*]]: !llvm.ptr, %[[ARG0:.*]]: i32, %[[ARG1:.*]]: i1, %[[ARG2:.*]]: f64
spirv.func @function_pointer_calls(%fp: !spirv.ptr<(i32, i1, f64) -> i32, CodeSectionINTEL>, %vfp: !spirv.ptr<() -> (), CodeSectionINTEL>, %arg0: i32, %arg1: i1, %arg2: f64) -> i32 "None" {
  // CHECK: llvm.call %[[VFP]]() : !llvm.ptr, () -> ()
  // CHECK: %[[RES:.*]] = llvm.call %[[FP]](%[[ARG0]], %[[ARG1]], %[[ARG2]]) : !llvm.ptr, (i32, i1, f64) -> i32
  // CHECK: llvm.return %[[RES]] : i32
  // OPENCL: llvm.call spir_funccc %{{.*}}() : !llvm.ptr, () -> ()
  // OPENCL: llvm.call spir_funccc %{{.*}}(%{{.*}}) : !llvm.ptr, (i32, i1, f64) -> i32
  spirv.INTEL.FunctionPointerCall %vfp() : !spirv.ptr<() -> (), CodeSectionINTEL>, () -> ()
  %0 = spirv.INTEL.FunctionPointerCall %fp(%arg0, %arg1, %arg2) : !spirv.ptr<(i32, i1, f64) -> i32, CodeSectionINTEL>, (i32, i1, f64) -> i32
  spirv.ReturnValue %0 : i32
}

spirv.module Physical64 OpenCL {
  spirv.EntryPoint "Kernel" @kernel_after_builtin
  // CHECK: llvm.func @_Z22__spirv_ControlBarrieriii(i32, i32, i32)
  // OPENCL: llvm.func spir_funccc @_Z22__spirv_ControlBarrieriii(i32, i32, i32)
  spirv.func @_Z22__spirv_ControlBarrieriii(i32, i32, i32) "None" attributes {linkage_attributes = #spirv.linkage_attributes<linkage_name = "_Z22__spirv_ControlBarrieriii", linkage_type = <Import>>}
  // CHECK: llvm.func spir_kernelcc @kernel_after_builtin()
  // CHECK: llvm.call @_Z22__spirv_ControlBarrieriii
  // OPENCL: llvm.func spir_kernelcc @kernel_after_builtin()
  // OPENCL: llvm.call spir_funccc @_Z22__spirv_ControlBarrieriii
  spirv.func @kernel_after_builtin() "None" {
    spirv.ControlBarrier <Workgroup>, <Device>, <Acquire|UniformMemory>
    spirv.Return
  }
}
