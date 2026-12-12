// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip %s | FileCheck %s

// RUN: %if spirv-tools %{ rm -rf %t %}
// RUN: %if spirv-tools %{ mkdir %t %}
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv --split-input-file --spirv-save-validation-files-with-prefix=%t/module %s %}
// RUN: %if spirv-tools %{ spirv-val %t %}

spirv.module Physical64 OpenCL requires #spirv.vce<v1.0, [Kernel, Addresses, Linkage, Int64, UntypedPointersKHR], [SPV_KHR_untyped_pointers]> {
  // CHECK: spirv.SpecConstant @sc = 1.000000e+00 : f32
  spirv.SpecConstant @sc = 1.0 : f32
  // CHECK: spirv.GlobalVariable @init_var data_type(f32) initializer(@sc) : !spirv.untyped_ptr<CrossWorkgroup>
  spirv.GlobalVariable @init_var data_type(f32) initializer(@sc) : !spirv.untyped_ptr<CrossWorkgroup>
  // CHECK: spirv.GlobalVariable @wg_var data_type(!spirv.array<4 x f32>) : !spirv.untyped_ptr<Workgroup>
  spirv.GlobalVariable @wg_var data_type(!spirv.array<4 x f32>) : !spirv.untyped_ptr<Workgroup>
  // CHECK: spirv.GlobalVariable @cwg_var : !spirv.untyped_ptr<CrossWorkgroup>
  spirv.GlobalVariable @cwg_var : !spirv.untyped_ptr<CrossWorkgroup>

  // CHECK-LABEL: spirv.func @untyped_ptr_arg
  // CHECK-SAME: !spirv.untyped_ptr<CrossWorkgroup>
  // CHECK-SAME: !spirv.untyped_ptr<Workgroup>
  spirv.func @untyped_ptr_arg(%arg0: !spirv.untyped_ptr<CrossWorkgroup>, %arg1: !spirv.untyped_ptr<Workgroup>) "None" attributes {
    linkage_attributes = #spirv.linkage_attributes<linkage_name = "untyped_ptr_arg", linkage_type = <Export>>
  } {
    spirv.Return
  }

  // CHECK-LABEL: spirv.func @untyped_load_store
  spirv.func @untyped_load_store(%arg0: !spirv.untyped_ptr<CrossWorkgroup>, %arg1: !spirv.untyped_ptr<Workgroup>) "None" attributes {
    linkage_attributes = #spirv.linkage_attributes<linkage_name = "untyped_load_store", linkage_type = <Export>>
  } {
    // CHECK: %[[V:.*]] = spirv.Load %{{.*}} ["Aligned", 4] : !spirv.untyped_ptr<CrossWorkgroup> -> f32
    %0 = spirv.Load %arg0 ["Aligned", 4] : !spirv.untyped_ptr<CrossWorkgroup> -> f32
    // CHECK: spirv.Store %{{.*}}, %[[V]] : !spirv.untyped_ptr<Workgroup>, f32
    spirv.Store %arg1, %0 : !spirv.untyped_ptr<Workgroup>, f32
    spirv.Return
  }

  // CHECK-LABEL: spirv.func @untyped_access_chain
  spirv.func @untyped_access_chain(%arg0: !spirv.untyped_ptr<CrossWorkgroup>, %arg1: !spirv.ptr<!spirv.array<4 x f32>, CrossWorkgroup>, %arg2: i32, %arg3: i64) "None" attributes {
    linkage_attributes = #spirv.linkage_attributes<linkage_name = "untyped_access_chain", linkage_type = <Export>>
  } {
    %c1 = spirv.Constant 1 : i32
    // CHECK: spirv.KHR.UntypedAccessChain base_type(!spirv.struct<(f32, !spirv.array<4 x f32>)>) %{{.*}}[%{{.*}}, %{{.*}}] : !spirv.untyped_ptr<CrossWorkgroup>, i32, i32 -> !spirv.untyped_ptr<CrossWorkgroup>
    %0 = spirv.KHR.UntypedAccessChain base_type(!spirv.struct<(f32, !spirv.array<4 x f32>)>) %arg0[%c1, %arg2] : !spirv.untyped_ptr<CrossWorkgroup>, i32, i32 -> !spirv.untyped_ptr<CrossWorkgroup>
    // CHECK: spirv.KHR.UntypedInBoundsAccessChain base_type(!spirv.array<4 x f32>) %{{.*}}[%{{.*}}] : !spirv.ptr<!spirv.array<4 x f32>, CrossWorkgroup>, i32 -> !spirv.untyped_ptr<CrossWorkgroup>
    %1 = spirv.KHR.UntypedInBoundsAccessChain base_type(!spirv.array<4 x f32>) %arg1[%arg2] : !spirv.ptr<!spirv.array<4 x f32>, CrossWorkgroup>, i32 -> !spirv.untyped_ptr<CrossWorkgroup>
    // CHECK: spirv.KHR.UntypedPtrAccessChain base_type(!spirv.struct<(f32, i32)>) %{{.*}}[%{{.*}} %{{.*}}] : !spirv.untyped_ptr<CrossWorkgroup>, i64, i32 -> !spirv.untyped_ptr<CrossWorkgroup>
    %2 = spirv.KHR.UntypedPtrAccessChain base_type(!spirv.struct<(f32, i32)>) %arg0[%arg3 %c1] : !spirv.untyped_ptr<CrossWorkgroup>, i64, i32 -> !spirv.untyped_ptr<CrossWorkgroup>
    // CHECK: spirv.KHR.UntypedInBoundsPtrAccessChain base_type(f32) %{{.*}}[%{{.*}}] : !spirv.untyped_ptr<CrossWorkgroup>, i64 -> !spirv.untyped_ptr<CrossWorkgroup>
    %3 = spirv.KHR.UntypedInBoundsPtrAccessChain base_type(f32) %arg0[%arg3] : !spirv.untyped_ptr<CrossWorkgroup>, i64 -> !spirv.untyped_ptr<CrossWorkgroup>
    %4 = spirv.Load %0 : !spirv.untyped_ptr<CrossWorkgroup> -> f32
    spirv.Store %3, %4 : !spirv.untyped_ptr<CrossWorkgroup>, f32
    spirv.Return
  }

  // CHECK-LABEL: spirv.func @untyped_global
  spirv.func @untyped_global(%arg0: f32) "None" attributes {
    linkage_attributes = #spirv.linkage_attributes<linkage_name = "untyped_global", linkage_type = <Export>>
  } {
    // CHECK: %[[WG:.*]] = spirv.mlir.addressof @wg_var : !spirv.untyped_ptr<Workgroup>
    // CHECK: spirv.Store %[[WG]], %{{.*}} ["Aligned", 4] : !spirv.untyped_ptr<Workgroup>, f32
    %0 = spirv.mlir.addressof @wg_var : !spirv.untyped_ptr<Workgroup>
    spirv.Store %0, %arg0 ["Aligned", 4] : !spirv.untyped_ptr<Workgroup>, f32
    // CHECK: %[[CWG:.*]] = spirv.mlir.addressof @cwg_var : !spirv.untyped_ptr<CrossWorkgroup>
    // CHECK: spirv.Load %[[CWG]] : !spirv.untyped_ptr<CrossWorkgroup> -> i32
    %1 = spirv.mlir.addressof @cwg_var : !spirv.untyped_ptr<CrossWorkgroup>
    %2 = spirv.Load %1 : !spirv.untyped_ptr<CrossWorkgroup> -> i32
    spirv.Return
  }
}
