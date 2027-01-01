// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -x hlsl -finclude-default-header -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s
// RUN: %if spirv-registered-target %{ %clang_cc1 -triple spirv-pc-vulkan1.3-library -x hlsl -finclude-default-header -O0 -emit-obj -o %t %s %}

// Stage inputs and outputs of signed integers, or of vectors, matrices or
// arrays of them, are marked `!spirv.signed`.

// CHECK-DAG: @A0 = {{.*}} i32, {{.*}}!spirv.signed ![[#SIGNED:]]
// CHECK-DAG: @B0 = {{.*}} <2 x i32>, {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @C0 = {{.*}} [2 x <2 x i32>], {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @D0 = {{.*}} [2 x i32], {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @E0 = {{.*}} i32, !spirv.Decorations ![[#]]{{$}}
// CHECK-DAG: @F0 = {{.*}} float, !spirv.Decorations ![[#]]{{$}}
// CHECK-DAG: @SV_ViewID = {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @SV_StartVertexLocation = {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @SV_StartInstanceLocation = {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @G0 = {{.*}} i32, {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @H0 = {{.*}} i32, !spirv.Decorations ![[#]]{{$}}
// CHECK-DAG: @SV_VertexID = {{.*}} i32, !spirv.Decorations ![[#]]{{$}}
// CHECK-DAG: @R0 = {{.*}} i32, {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @SV_Coverage = {{.*}} [1 x i32], {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: ![[#SIGNED]] = !{}

// [[vk::ext_builtin_*]] globals are marked too. Copying the array below lowers
// to a memcpy at -O0.
// CHECK-DAG: @_ZL8Instance = {{.*}} i32, {{.*}}!spirv.signed ![[#SIGNED]]
// CHECK-DAG: @SampleMask = {{.*}} [1 x i32], {{.*}}!spirv.signed ![[#SIGNED]]

struct VSIn {
  int a : A;
  int2 b : B;
  int2x2 c : C;
  int d[2] : D;
  uint e : E;
  float f : F;
};

struct VSOut {
  float4 pos : SV_Position;
  nointerpolation int g : G;
  nointerpolation uint h : H;
};

// SV_VertexID must be unsigned, so its built-in is not marked.
[shader("vertex")]
VSOut vs_main(VSIn i, uint vid : SV_VertexID, int view : SV_ViewID,
              int base_vertex : SV_StartVertexLocation,
              int base_instance : SV_StartInstanceLocation) {
  VSOut o;
  o.pos = i.f;
  o.g = i.a + i.b.x + i.c[1][1] + i.d[1] + view + base_vertex + base_instance;
  o.h = i.e + vid;
  return o;
}

[[vk::ext_builtin_input(/* InstanceIndex */ 43)]] static const int Instance;

// A signed return value.
[shader("vertex")]
int vs_ret() : R {
  return Instance;
}

[[vk::ext_builtin_output(/* SampleMask */ 20)]] static int SampleMask[1];

[shader("pixel")]
float4 ps_main(nointerpolation int mask[1] : M, int cov : SV_Coverage)
    : SV_Target {
  SampleMask = mask;
  return (float)cov;
}
