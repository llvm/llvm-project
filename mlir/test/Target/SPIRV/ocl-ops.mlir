// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip %s | FileCheck %s

// RUN: %if spirv-tools %{ rm -rf %t %}
// RUN: %if spirv-tools %{ mkdir %t %}
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv --split-input-file --spirv-save-validation-files-with-prefix=%t/module %s %}
// RUN: %if spirv-tools %{ spirv-val %t %}

spirv.module Physical64 OpenCL requires #spirv.vce<v1.0, [Kernel, Addresses, Int64, Vector16, Linkage], []> {
  spirv.func @float_insts(%arg0 : f32) "None" {
    // CHECK: {{%.*}} = spirv.CL.exp {{%.*}} : f32
    %0 = spirv.CL.exp %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.fabs {{%.*}} : f32
    %1 = spirv.CL.fabs %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.sin {{%.*}} : f32
    %2 = spirv.CL.sin %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.cos {{%.*}} : f32
    %3 = spirv.CL.cos %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.log {{%.*}} : f32
    %4 = spirv.CL.log %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.exp2 {{%.*}} : f32
    %exp2 = spirv.CL.exp2 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.exp10 {{%.*}} : f32
    %exp10 = spirv.CL.exp10 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.log2 {{%.*}} : f32
    %log2 = spirv.CL.log2 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.log10 {{%.*}} : f32
    %log10 = spirv.CL.log10 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.sqrt {{%.*}} : f32
    %5 = spirv.CL.sqrt %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.ceil {{%.*}} : f32
    %6 = spirv.CL.ceil %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.floor {{%.*}} : f32
    %7 = spirv.CL.floor %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.pow {{%.*}}, {{%.*}} : f32
    %8 = spirv.CL.pow %arg0, %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.rsqrt {{%.*}} : f32
    %9 = spirv.CL.rsqrt %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.erf {{%.*}} : f32
    %10 = spirv.CL.erf %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.erfc {{%.*}} : f32
    %erfc = spirv.CL.erfc %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.trunc {{%.*}} : f32
    %11 = spirv.CL.trunc %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.cbrt {{%.*}} : f32
    %12 = spirv.CL.cbrt %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.copysign {{%.*}}, {{%.*}} : f32
    %copysign = spirv.CL.copysign %arg0, %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.expm1 {{%.*}} : f32
    %expm1 = spirv.CL.expm1 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.fdim {{%.*}}, {{%.*}} : f32
    %fdim = spirv.CL.fdim %arg0, %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.fmod {{%.*}}, {{%.*}} : f32
    %fmod = spirv.CL.fmod %arg0, %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.hypot {{%.*}}, {{%.*}} : f32
    %hypot = spirv.CL.hypot %arg0, %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.log1p {{%.*}} : f32
    %log1p = spirv.CL.log1p %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_cos {{%.*}} : f32
    %native_cos = spirv.CL.native_cos %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_exp {{%.*}} : f32
    %native_exp = spirv.CL.native_exp %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_exp2 {{%.*}} : f32
    %native_exp2 = spirv.CL.native_exp2 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_log {{%.*}} : f32
    %native_log = spirv.CL.native_log %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_log2 {{%.*}} : f32
    %native_log2 = spirv.CL.native_log2 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_log10 {{%.*}} : f32
    %native_log10 = spirv.CL.native_log10 %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_sin {{%.*}} : f32
    %native_sin = spirv.CL.native_sin %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.native_sqrt {{%.*}} : f32
    %native_sqrt = spirv.CL.native_sqrt %arg0 : f32
    spirv.Return
  }

  spirv.func @integer_insts(%arg0 : i32) "None" {
    // CHECK: {{%.*}} = spirv.CL.s_abs {{%.*}} : i32
    %0 = spirv.CL.s_abs %arg0 : i32
    // CHECK: {{%.*}} = spirv.CL.clz {{%.*}} : i32
    %1 = spirv.CL.clz %arg0 : i32
    // CHECK: {{%.*}} = spirv.CL.ctz {{%.*}} : i32
    %2 = spirv.CL.ctz %arg0 : i32
    spirv.Return
  }

  spirv.func @integer_vec_insts(%arg0 : vector<3xi32>) "None" {
    // CHECK: {{%.*}} = spirv.CL.ctz {{%.*}} : vector<3xi32>
    %0 = spirv.CL.ctz %arg0 : vector<3xi32>
    spirv.Return
  }

  spirv.func @vector_size16(%arg0 : vector<16xf32>) "None" {
    // CHECK: {{%.*}} = spirv.CL.fabs {{%.*}} : vector<16xf32>
    %0 = spirv.CL.fabs %arg0 : vector<16xf32>
    spirv.Return
  }

  spirv.func @fma(%arg0 : f32, %arg1 : f32, %arg2 : f32) "None" {
    // CHECK: spirv.CL.fma {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : f32
    %13 = spirv.CL.fma %arg0, %arg1, %arg2 : f32
    spirv.Return
  }

  spirv.func @mad(%arg0 : f32, %arg1 : f32, %arg2 : f32) "None" {
    // CHECK: spirv.CL.mad {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : f32
    %0 = spirv.CL.mad %arg0, %arg1, %arg2 : f32
    spirv.Return
  }

  spirv.func @float_int_insts(%arg0 : f32, %arg1 : i32) "None" {
    // CHECK: {{%.*}} = spirv.CL.ldexp {{%.*}}, {{%.*}} : f32, i32 -> f32
    %0 = spirv.CL.ldexp %arg0, %arg1 : f32, i32 -> f32
    // CHECK: {{%.*}} = spirv.CL.pown {{%.*}}, {{%.*}} : f32, i32 -> f32
    %1 = spirv.CL.pown %arg0, %arg1 : f32, i32 -> f32
    // CHECK: {{%.*}} = spirv.CL.rootn {{%.*}}, {{%.*}} : f32, i32 -> f32
    %2 = spirv.CL.rootn %arg0, %arg1 : f32, i32 -> f32
    spirv.Return
  }

  spirv.func @float_int_vec_insts(%arg0 : vector<3xf32>, %arg1 : vector<3xi32>) "None" {
    // CHECK: {{%.*}} = spirv.CL.ldexp {{%.*}}, {{%.*}} : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    %0 = spirv.CL.ldexp %arg0, %arg1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    // CHECK: {{%.*}} = spirv.CL.pown {{%.*}}, {{%.*}} : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    %1 = spirv.CL.pown %arg0, %arg1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    // CHECK: {{%.*}} = spirv.CL.rootn {{%.*}}, {{%.*}} : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    %2 = spirv.CL.rootn %arg0, %arg1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    spirv.Return
  }

  spirv.func @fract(%arg0 : f32, %arg1 : vector<3xf32>) "None" {
    // CHECK: [[FLOOR:%.*]] = spirv.Variable : !spirv.ptr<f32, Function>
    // CHECK: [[FLOORVEC:%.*]] = spirv.Variable : !spirv.ptr<vector<3xf32>, Function>
    %floor = spirv.Variable : !spirv.ptr<f32, Function>
    %floorvec = spirv.Variable : !spirv.ptr<vector<3xf32>, Function>
    // CHECK: {{%.*}} = spirv.CL.fract {{%.*}}, [[FLOOR]] : f32, !spirv.ptr<f32, Function> -> f32
    %0 = spirv.CL.fract %arg0, %floor : f32, !spirv.ptr<f32, Function> -> f32
    // CHECK: {{%.*}} = spirv.CL.fract {{%.*}}, [[FLOORVEC]] : vector<3xf32>, !spirv.ptr<vector<3xf32>, Function> -> vector<3xf32>
    %1 = spirv.CL.fract %arg1, %floorvec : vector<3xf32>, !spirv.ptr<vector<3xf32>, Function> -> vector<3xf32>
    spirv.Return
  }

  spirv.func @frexp(%arg0 : f32, %arg1 : vector<3xf32>) "None" {
    // CHECK: [[EXP:%.*]] = spirv.Variable : !spirv.ptr<i32, Function>
    // CHECK: [[EXPVEC:%.*]] = spirv.Variable : !spirv.ptr<vector<3xi32>, Function>
    %exp = spirv.Variable : !spirv.ptr<i32, Function>
    %expvec = spirv.Variable : !spirv.ptr<vector<3xi32>, Function>
    // CHECK: {{%.*}} = spirv.CL.frexp {{%.*}}, [[EXP]] : f32, !spirv.ptr<i32, Function> -> f32
    %0 = spirv.CL.frexp %arg0, %exp : f32, !spirv.ptr<i32, Function> -> f32
    // CHECK: {{%.*}} = spirv.CL.frexp {{%.*}}, [[EXPVEC]] : vector<3xf32>, !spirv.ptr<vector<3xi32>, Function> -> vector<3xf32>
    %1 = spirv.CL.frexp %arg1, %expvec : vector<3xf32>, !spirv.ptr<vector<3xi32>, Function> -> vector<3xf32>
    spirv.Return
  }

  spirv.func @ilogb(%arg0 : f32, %arg1 : vector<3xf32>) "None" {
    // CHECK: {{%.*}} = spirv.CL.ilogb {{%.*}} : f32 -> i32
    %0 = spirv.CL.ilogb %arg0 : f32 -> i32
    // CHECK: {{%.*}} = spirv.CL.ilogb {{%.*}} : vector<3xf32> -> vector<3xi32>
    %1 = spirv.CL.ilogb %arg1 : vector<3xf32> -> vector<3xi32>
    spirv.Return
  }

  spirv.func @sincos(%arg0 : f32, %arg1 : vector<3xf32>) "None" {
    // CHECK: [[COS:%.*]] = spirv.Variable : !spirv.ptr<f32, Function>
    // CHECK: [[COSVEC:%.*]] = spirv.Variable : !spirv.ptr<vector<3xf32>, Function>
    %cos = spirv.Variable : !spirv.ptr<f32, Function>
    %cosvec = spirv.Variable : !spirv.ptr<vector<3xf32>, Function>
    // CHECK: {{%.*}} = spirv.CL.sincos {{%.*}}, [[COS]] : f32, !spirv.ptr<f32, Function> -> f32
    %0 = spirv.CL.sincos %arg0, %cos : f32, !spirv.ptr<f32, Function> -> f32
    // CHECK: {{%.*}} = spirv.CL.sincos {{%.*}}, [[COSVEC]] : vector<3xf32>, !spirv.ptr<vector<3xf32>, Function> -> vector<3xf32>
    %1 = spirv.CL.sincos %arg1, %cosvec : vector<3xf32>, !spirv.ptr<vector<3xf32>, Function> -> vector<3xf32>
    spirv.Return
  }

  spirv.func @vloadn(%arg0 : i64, %arg1 : !spirv.ptr<f32, CrossWorkgroup>, %arg2 : !spirv.ptr<i32, Workgroup>) "None" {
    // CHECK: {{%.*}} = spirv.CL.vloadn {{%.*}}, {{%.*}}, 4 : i64, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
    %0 = spirv.CL.vloadn %arg0, %arg1, 4 : i64, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
    // CHECK: {{%.*}} = spirv.CL.vloadn {{%.*}}, {{%.*}}, 16 : i64, !spirv.ptr<i32, Workgroup> -> vector<16xi32>
    %1 = spirv.CL.vloadn %arg0, %arg2, 16 : i64, !spirv.ptr<i32, Workgroup> -> vector<16xi32>
    spirv.Return
  }

  spirv.func @maxmin(%arg0 : f32, %arg1 : f32, %arg2 : i32, %arg3 : i32) "None" {
    // CHECK: {{%.*}} = spirv.CL.fmax {{%.*}}, {{%.*}} : f32
    %1 = spirv.CL.fmax %arg0, %arg1 : f32
    // CHECK: {{%.*}} = spirv.CL.s_max {{%.*}}, {{%.*}} : i32
    %2 = spirv.CL.s_max %arg2, %arg3 : i32
    // CHECK: {{%.*}} = spirv.CL.u_max {{%.*}}, {{%.*}} : i32
    %3 = spirv.CL.u_max %arg2, %arg3 : i32

    // CHECK: {{%.*}} = spirv.CL.fmin {{%.*}}, {{%.*}} : f32
    %4 = spirv.CL.fmin %arg0, %arg1 : f32
    // CHECK: {{%.*}} = spirv.CL.s_min {{%.*}}, {{%.*}} : i32
    %5 = spirv.CL.s_min %arg2, %arg3 : i32
    // CHECK: {{%.*}} = spirv.CL.u_min {{%.*}}, {{%.*}} : i32
    %6 = spirv.CL.u_min %arg2, %arg3 : i32

    // CHECK: {{%.*}} = spirv.CL.fmax_common {{%.*}}, {{%.*}} : f32
    %7 = spirv.CL.fmax_common %arg0, %arg1 : f32
    // CHECK: {{%.*}} = spirv.CL.fmin_common {{%.*}}, {{%.*}} : f32
    %8 = spirv.CL.fmin_common %arg0, %arg1 : f32
    spirv.Return
  }

  spirv.func @clamp(%arg0 : f32, %arg1 : i32, %arg2 : i32) "None" {
    // CHECK: {{%.*}} = spirv.CL.fclamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : f32
    %0 = spirv.CL.fclamp %arg0, %arg0, %arg0 : f32
    // CHECK: {{%.*}} = spirv.CL.s_clamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : i32
    %1 = spirv.CL.s_clamp %arg1, %arg2, %arg2 : i32
    // CHECK: {{%.*}} = spirv.CL.u_clamp {{%[^,]*}}, {{%[^,]*}}, {{%[^,]*}} : i32
    %2 = spirv.CL.u_clamp %arg1, %arg2, %arg2 : i32
    spirv.Return
  }

  spirv.func @addsubsat(%arg0 : i32, %arg1 : i32) "None" {
    // CHECK: {{%.*}} = spirv.CL.s_add_sat {{%.*}}, {{%.*}} : i32
    %0 = spirv.CL.s_add_sat %arg0, %arg1 : i32
    // CHECK: {{%.*}} = spirv.CL.u_add_sat {{%.*}}, {{%.*}} : i32
    %1 = spirv.CL.u_add_sat %arg0, %arg1 : i32
    // CHECK: {{%.*}} = spirv.CL.s_sub_sat {{%.*}}, {{%.*}} : i32
    %2 = spirv.CL.s_sub_sat %arg0, %arg1 : i32
    // CHECK: {{%.*}} = spirv.CL.u_sub_sat {{%.*}}, {{%.*}} : i32
    %3 = spirv.CL.u_sub_sat %arg0, %arg1 : i32
    spirv.Return
  }
}
