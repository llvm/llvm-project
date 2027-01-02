; RUN: opt -passes=slp-vectorizer -S %s | FileCheck %s

target triple = "x86_64-unknown-linux-gnu"

define void @round4(ptr noalias %src, ptr noalias %dst) #0 {
; CHECK-LABEL: define void @round4(
; CHECK: call <4 x i32> @llvm.x86.cvtss2si.v4i32
; CHECK: store <4 x i32>
entry:
  %s1 = getelementptr float, ptr %src, i64 1
  %s2 = getelementptr float, ptr %src, i64 2
  %s3 = getelementptr float, ptr %src, i64 3
  %x0 = load float, ptr %src, align 4
  %x1 = load float, ptr %s1, align 4
  %x2 = load float, ptr %s2, align 4
  %x3 = load float, ptr %s3, align 4
  %r0 = call i32 @llvm.x86.cvtss2si.i32(float %x0)
  %r1 = call i32 @llvm.x86.cvtss2si.i32(float %x1)
  %r2 = call i32 @llvm.x86.cvtss2si.i32(float %x2)
  %r3 = call i32 @llvm.x86.cvtss2si.i32(float %x3)
  %d1 = getelementptr i32, ptr %dst, i64 1
  %d2 = getelementptr i32, ptr %dst, i64 2
  %d3 = getelementptr i32, ptr %dst, i64 3
  store i32 %r0, ptr %dst, align 4
  store i32 %r1, ptr %d1, align 4
  store i32 %r2, ptr %d2, align 4
  store i32 %r3, ptr %d3, align 4
  ret void
}

define void @truncate4(ptr noalias %src, ptr noalias %dst) #0 {
; CHECK-LABEL: define void @truncate4(
; CHECK: call <4 x i32> @llvm.x86.cvttss2si.v4i32
; CHECK: store <4 x i32>
entry:
  %s1 = getelementptr float, ptr %src, i64 1
  %s2 = getelementptr float, ptr %src, i64 2
  %s3 = getelementptr float, ptr %src, i64 3
  %x0 = load float, ptr %src, align 4
  %x1 = load float, ptr %s1, align 4
  %x2 = load float, ptr %s2, align 4
  %x3 = load float, ptr %s3, align 4
  %r0 = call i32 @llvm.x86.cvttss2si.i32(float %x0)
  %r1 = call i32 @llvm.x86.cvttss2si.i32(float %x1)
  %r2 = call i32 @llvm.x86.cvttss2si.i32(float %x2)
  %r3 = call i32 @llvm.x86.cvttss2si.i32(float %x3)
  %d1 = getelementptr i32, ptr %dst, i64 1
  %d2 = getelementptr i32, ptr %dst, i64 2
  %d3 = getelementptr i32, ptr %dst, i64 3
  store i32 %r0, ptr %dst, align 4
  store i32 %r1, ptr %d1, align 4
  store i32 %r2, ptr %d2, align 4
  store i32 %r3, ptr %d3, align 4
  ret void
}

declare i32 @llvm.x86.cvtss2si.i32(float)
declare i32 @llvm.x86.cvttss2si.i32(float)

attributes #0 = { "target-features"="+avx512f,+avx512vl,+avx2,+sse2" }
