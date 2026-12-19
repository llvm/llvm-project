; RUN: opt -passes='function(instcombine),loop-vectorize' -force-vector-width=4 -force-vector-interleave=1 -S %s | FileCheck %s

target triple = "i686-unknown-linux-gnu"

define void @round_sse1(ptr noalias %src, ptr noalias %dst, i32 %n) #0 {
; CHECK-LABEL: @round_sse1(
; CHECK-NOT: call <{{[0-9]+}} x i32> @llvm.x86.cvtss2si
; CHECK: call i32 @llvm.x86.cvtss2si.i32
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %src.gep = getelementptr inbounds float, ptr %src, i32 %iv
  %x = load float, ptr %src.gep, align 4
  %x.vec = insertelement <4 x float> poison, float %x, i64 0
  %result = call i32 @llvm.x86.sse.cvtss2si(<4 x float> %x.vec)
  %dst.gep = getelementptr inbounds i32, ptr %dst, i32 %iv
  store i32 %result, ptr %dst.gep, align 4
  %iv.next = add nuw i32 %iv, 1
  %done = icmp eq i32 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

declare i32 @llvm.x86.sse.cvtss2si(<4 x float>)

attributes #0 = { "target-features"="+sse,-sse2" }
