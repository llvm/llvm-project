; RUN: opt -passes='function(instcombine),loop-vectorize' -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=AUTO
; RUN: opt -passes='function(instcombine),loop-vectorize' -force-vector-width=2 -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=VF2
; RUN: opt -passes='function(instcombine),loop-vectorize' -force-vector-width=4 -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=VF4
; RUN: opt -passes='function(instcombine),loop-vectorize' -force-vector-width=8 -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=VF8
; RUN: opt -passes='function(instcombine),loop-vectorize' -force-vector-width=16 -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=VF16
; RUN: opt -passes='function(instcombine),loop-vectorize' -force-vector-width=32 -force-vector-interleave=1 -S %s | FileCheck %s --check-prefix=VF32

target triple = "x86_64-unknown-linux-gnu"

define void @round_current(ptr noalias %src, ptr noalias %dst, i64 %n) #0 {
; AUTO: call <16 x i32> @llvm.x86.cvtss2si.v16i32
; VF2: call <2 x i32> @llvm.x86.cvtss2si.v2i32
; VF4: call <4 x i32> @llvm.x86.cvtss2si.v4i32
; VF8: call <8 x i32> @llvm.x86.cvtss2si.v8i32
; VF16: call <16 x i32> @llvm.x86.cvtss2si.v16i32
; VF32: call <32 x i32> @llvm.x86.cvtss2si.v32i32
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %src.gep = getelementptr inbounds float, ptr %src, i64 %iv
  %x = load float, ptr %src.gep, align 4
  %x.vec = insertelement <4 x float> poison, float %x, i64 0
  %result = call i32 @llvm.x86.sse.cvtss2si(<4 x float> %x.vec)
  %dst.gep = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %result, ptr %dst.gep, align 4
  %iv.next = add nuw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @truncate(ptr noalias %src, ptr noalias %dst, i64 %n) #0 {
; AUTO: call <16 x i32> @llvm.x86.cvttss2si.v16i32
; VF2: call <2 x i32> @llvm.x86.cvttss2si.v2i32
; VF4: call <4 x i32> @llvm.x86.cvttss2si.v4i32
; VF8: call <8 x i32> @llvm.x86.cvttss2si.v8i32
; VF16: call <16 x i32> @llvm.x86.cvttss2si.v16i32
; VF32: call <32 x i32> @llvm.x86.cvttss2si.v32i32
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %src.gep = getelementptr inbounds float, ptr %src, i64 %iv
  %x = load float, ptr %src.gep, align 4
  %x.vec = insertelement <4 x float> poison, float %x, i64 0
  %result = call i32 @llvm.x86.sse.cvttss2si(<4 x float> %x.vec)
  %dst.gep = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %result, ptr %dst.gep, align 4
  %iv.next = add nuw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @strict_negative(<4 x float> %x) strictfp {
; VF2-LABEL: @strict_negative(
; VF2: call i32 @llvm.x86.sse.cvtss2si
  %result = call i32 @llvm.x86.sse.cvtss2si(<4 x float> %x) strictfp
  ret i32 %result
}

declare i32 @llvm.x86.sse.cvtss2si(<4 x float>)
declare i32 @llvm.x86.sse.cvttss2si(<4 x float>)

attributes #0 = { "target-features"="+avx512f,+avx512vl,+avx2,+sse2" }
