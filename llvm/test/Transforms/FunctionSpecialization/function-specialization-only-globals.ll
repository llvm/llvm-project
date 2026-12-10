; RUN: opt -passes="ipsccp<func-spec-only>" -funcspec-min-function-size=1 -S < %s | FileCheck %s --implicit-check-not=@rec.specialized
; RUN: opt -passes='function(require<assumptions>),ipsccp<func-spec-only>' -funcspec-min-function-size=1 -disable-output -debug-pass-manager %s 2>&1 | FileCheck %s --check-prefix=INVALIDATED

; The constant stack value passed to the recursive @rec is promoted to a
; global, but the specialization is unprofitable, so no clone is created. The
; pass must still report that it changed the IR.

; INVALIDATED: Invalidating analysis: BlockFrequencyAnalysis on rec

; CHECK: @specialized.arg.1 = internal constant i32 5

declare void @use(ptr)

define internal void @rec(ptr readonly %p, i1 %c) {
entry:
  call void @use(ptr %p)
  br i1 %c, label %again, label %exit
again:
  call void @rec(ptr %p, i1 false)
  br label %exit
exit:
  ret void
}

; CHECK-LABEL: define void @main(
; CHECK:         call void @rec(ptr @specialized.arg.1, i1 %c)
define void @main(i1 %c) {
  %a = alloca i32
  store i32 5, ptr %a
  call void @rec(ptr %a, i1 %c)
  ret void
}
