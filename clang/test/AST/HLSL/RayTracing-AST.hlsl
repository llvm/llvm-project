// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-compute -x hlsl -ast-dump -disable-llvm-passes -finclude-default-header -o - %s | FileCheck %s

RaytracingAccelerationStructure Scene : register(t0);

[numthreads(1, 1, 1)]
void main() {
  RayQuery<RAY_FLAG_NONE> Q;
  RayDesc Ray = {float3(0, 0, 1), 0.0, float3(0, 0, -1), 100.0};
  Q.TraceRayInline(Scene, RAY_FLAG_NONE, 0xFF, Ray);
  Q.Proceed();
  (void)Q.CommittedStatus();
}

// RayDesc is a plain aggregate.
// CHECK: CXXRecordDecl {{.*}} implicit referenced class RayDesc definition
// CHECK: FieldDecl {{.*}} Origin 'vector<float, 3>'
// CHECK: FieldDecl {{.*}} TMin 'float'
// CHECK: FieldDecl {{.*}} Direction 'vector<float, 3>'
// CHECK: FieldDecl {{.*}} TMax 'float'

// The acceleration structure is an SRV handle marked as such, without a
// contained type.
// CHECK: CXXRecordDecl {{.*}} class RaytracingAccelerationStructure definition
// CHECK: FieldDecl {{.*}} implicit referenced __handle '__hlsl_resource_t
// CHECK-SAME{LITERAL}: [[hlsl::resource_class("SRV")]]
// CHECK-SAME{LITERAL}: [[hlsl::is_acceleration_structure]]'

// The class template has a single unsigned flags parameter.
// CHECK: ClassTemplateDecl {{.*}} RayQuery
// CHECK: NonTypeTemplateParmDecl {{.*}} 'unsigned int' depth 0 index 0 flags

// The ray query is held in a handle of its own builtin type, which makes the
// class intangible but not a resource record.
// CHECK: CXXRecordDecl {{.*}} implicit class RayQuery definition
// CHECK: FieldDecl {{.*}} implicit __handle '__hlsl_rayquery_t'

// The constructor allocates the ray query.
// CHECK: CXXConstructorDecl {{.*}} RayQuery<flags> 'void ()'
// CHECK: DeclRefExpr {{.*}} '<builtin fn type>' Function {{.*}} '__builtin_hlsl_rayquery_allocate'

// The methods call builtins on the handle and require shader model 6.5.
// CHECK: CXXMethodDecl {{.*}} TraceRayInline 'void (hlsl::RaytracingAccelerationStructure, unsigned int, unsigned int, hlsl::RayDesc)'
// CHECK: DeclRefExpr {{.*}} '<builtin fn type>' Function {{.*}} '__builtin_hlsl_rayquery_trace_ray_inline'
// CHECK: AvailabilityAttr {{.*}} shadermodel 6.5
// CHECK: CXXMethodDecl {{.*}} Proceed 'bool ()'
// CHECK: DeclRefExpr {{.*}} '<builtin fn type>' Function {{.*}} '__builtin_hlsl_rayquery_proceed'
// CHECK: CXXMethodDecl {{.*}} CommittedStatus 'unsigned int ()'
// CHECK: DeclRefExpr {{.*}} '<builtin fn type>' Function {{.*}} '__builtin_hlsl_rayquery_committed_status'
