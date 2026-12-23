; RUN: opt -S -scalarizer -dxil-op-lower %s | FileCheck %s
; RUN: llc %s -o - | FileCheck %s --check-prefix=FLAGS

target triple = "dxil-pc-shadermodel6.5-compute"

; FLAGS: ras

define void @test_rayquery(i32 %flags) #0 {
  %as = call target("dx.RTAS") @llvm.dx.resource.handlefrombinding.tdx.RTASt(i32 0, i32 0, i32 1, i32 0, ptr null)
  ; CHECK: [[AS:%.*]] = call %dx.types.Handle @dx.op.createHandle(i32 57, i8 0, i32 0, i32 0, i1 false)

  %q = call i32 @llvm.dx.rayquery.allocate(i32 %flags)
  ; CHECK: [[Q:%.*]] = call i32 @dx.op.allocateRayQuery(i32 178, i32 %flags)

  call void @llvm.dx.rayquery.trace.ray.inline.tdx.RTASt(i32 %q, target("dx.RTAS") %as, i32 0, i32 255, float 0.0, float 0.0, float 1.0, float 0.0, float 0.0, float 0.0, float -1.0, float 100.0)
  ; CHECK: call void @dx.op.rayQuery_TraceRayInline(i32 179, i32 [[Q]], %dx.types.Handle [[AS]], i32 0, i32 255, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float -1.000000e+00, float 1.000000e+02)

  %p = call i1 @llvm.dx.rayquery.proceed(i32 %q)
  ; CHECK: call i1 @dx.op.rayQuery_Proceed.i1(i32 180, i32 [[Q]])

  %s = call i32 @llvm.dx.rayquery.committed.status(i32 %q)
  ; CHECK: call i32 @dx.op.rayQuery_StateScalar.i32(i32 184, i32 [[Q]])
  ret void
}

attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
