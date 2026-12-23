// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-library -finclude-default-header -x hlsl -ast-dump %s | FileCheck %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-library -finclude-default-header -x hlsl -emit-pch -o %t %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-library -finclude-default-header -x hlsl -include-pch %t -ast-dump-all %S/Inputs/empty.hlsl | FileCheck %s

// The ray tracing types, including the ray query builtin type and the
// attributed acceleration structure handle, survive a PCH round trip.

// CHECK: VarDecl {{.*}} Scene 'RaytracingAccelerationStructure'
RaytracingAccelerationStructure Scene : register(t0);

// CHECK: FunctionDecl {{.*}} Status 'uint (inout RayQuery<RAY_FLAG_NONE>)'
uint Status(inout RayQuery<RAY_FLAG_NONE> Query) {
  return Query.CommittedStatus();
}

// CHECK: FieldDecl {{.*}} Q 'RayQuery<RAY_FLAG_NONE>'
struct Wrapper {
  RayQuery<RAY_FLAG_NONE> Q;
};

// CHECK: FunctionDecl {{.*}} Trace 'void (RaytracingAccelerationStructure, RayDesc)'
void Trace(RaytracingAccelerationStructure AS, RayDesc Ray) {
  RayQuery<RAY_FLAG_NONE> Q;
  Q.TraceRayInline(AS, RAY_FLAG_NONE, 0xFF, Ray);
}
