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

// CHECK-LABEL: llvm.func @byval_sret(
// CHECK-SAME: %{{.*}}: !llvm.ptr {llvm.align = 4 : i64, llvm.sret = !llvm.struct<(i32, i64)>},
// CHECK-SAME: %{{.*}}: !llvm.ptr {llvm.align = 16 : i64, llvm.byval = !llvm.struct<(i32, i64)>}, %{{.*}}: i32)
spirv.func @byval_sret(
    %sret: !spirv.ptr<!spirv.struct<(i32, i64)>, Function> {spirv.alignment = 4 : i32, spirv.func_param_attr = [#spirv.function_parameter_attribute<Sret>]},
    %byval: !spirv.ptr<!spirv.struct<(i32, i64)>, Function> {
      spirv.alignment = 16 : i32,
      spirv.func_param_attr = [#spirv.function_parameter_attribute<NoWrite>, #spirv.function_parameter_attribute<ByVal>]},
    %none: i32) "None" {
  spirv.Return
}

// CHECK-LABEL: llvm.func @byval_alignment(
// CHECK-SAME: %{{.*}}: !llvm.ptr {llvm.align = 4 : i64, llvm.byval = i32},
// CHECK-SAME: %{{.*}}: !llvm.ptr {llvm.align = 2147483648 : i64, llvm.byval = i32},
// CHECK-SAME: %{{.*}}: !llvm.ptr {llvm.byval = i32})
spirv.func @byval_alignment(
    %a: !spirv.ptr<i32, Function> {spirv.alignment = 12 : i32, spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]},
    %b: !spirv.ptr<i32, Function> {spirv.alignment = -2147483648 : i32, spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]},
    %c: !spirv.ptr<i32, Function> {spirv.alignment = 0 : i32, spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]}) "None" {
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FunctionCall
//===----------------------------------------------------------------------===//

// Covers callees converted before and after the call.
// CHECK-LABEL: llvm.func @call_abi_param_attrs
spirv.func @call_abi_param_attrs(%ptr: !spirv.ptr<!spirv.struct<(i32, i64)>, Function>, %i8: i8, %i16: i16, %i32: i32) "None" {
  // CHECK: llvm.call @byval_sret({{.*}}) : (!llvm.ptr {llvm.align = 4 : i64, llvm.sret = !llvm.struct<(i32, i64)>}, !llvm.ptr {llvm.align = 16 : i64, llvm.byval = !llvm.struct<(i32, i64)>}, i32) -> ()
  spirv.FunctionCall @byval_sret(%ptr, %ptr, %i32) : (!spirv.ptr<!spirv.struct<(i32, i64)>, Function>, !spirv.ptr<!spirv.struct<(i32, i64)>, Function>, i32) -> ()
  // CHECK: llvm.call @zext_sext({{.*}}) : (!llvm.ptr {llvm.byval = i32}, i8 {llvm.zeroext}, i16 {llvm.signext}) -> (i8 {llvm.zeroext})
  %var = spirv.Variable : !spirv.ptr<i32, Function>
  %0 = spirv.FunctionCall @zext_sext(%var, %i8, %i16) : (!spirv.ptr<i32, Function>, i8, i16) -> i8
  // Attributes set on the call are replaced.
  // CHECK: llvm.call @zext_sext({{.*}}) : (!llvm.ptr {llvm.byval = i32}, i8 {llvm.zeroext}, i16 {llvm.signext}) -> (i8 {llvm.zeroext})
  %1 = spirv.FunctionCall @zext_sext(%var, %i8, %i16) arg_attrs = [{llvm.align = 16 : i64}, {llvm.signext}, {}] res_attrs = [{llvm.signext}] : (!spirv.ptr<i32, Function>, i8, i16) -> i8
  // CHECK: llvm.call @return_value({{.*}}) : (i32) -> i32
  %2 = spirv.FunctionCall @return_value(%i32) arg_attrs = [{llvm.signext}] : (i32) -> i32
  spirv.Return
}

// CHECK: llvm.func @zext_sext(!llvm.ptr {llvm.byval = i32}, i8 {llvm.zeroext}, i16 {llvm.signext}) -> (i8 {llvm.zeroext})
spirv.func @zext_sext(
    !spirv.ptr<i32, Function> {spirv.func_param_attr = [#spirv.function_parameter_attribute<ByVal>]},
    i8 {spirv.func_param_attr = [#spirv.function_parameter_attribute<Zext>]},
    i16 {spirv.func_param_attr = [#spirv.function_parameter_attribute<Sext>]})
    -> (i8 {spirv.func_param_attr = [#spirv.function_parameter_attribute<Zext>]}) "None" attributes {
  linkage_attributes = #spirv.linkage_attributes<linkage_name = "zext_sext", linkage_type = <Import>>
}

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
