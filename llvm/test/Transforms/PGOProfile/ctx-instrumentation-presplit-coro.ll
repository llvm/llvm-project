; RUN: opt -passes=ctx-instr-gen,ctx-instr-lower -S < %s | FileCheck %s

declare void @bar()

define void @presplit_coro(i1 %cond) presplitcoroutine {
entry:
  br i1 %cond, label %yes, label %no
yes:
  call void @bar()
  br label %exit
no:
  br label %exit
exit:
  ret void
}

; CHECK-LABEL: define void @presplit_coro(i1 %cond) #0
; CHECK-NOT: llvm.instrprof
; CHECK-NOT: __llvm_ctx_profile_
; CHECK: call void @bar()
; CHECK-NOT: llvm.instrprof
; CHECK-NOT: __llvm_ctx_profile_
; CHECK: ret void
; CHECK: attributes #0 = { presplitcoroutine }
