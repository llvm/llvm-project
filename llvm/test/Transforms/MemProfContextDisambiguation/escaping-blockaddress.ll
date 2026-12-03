;; Check that we don't clone a function whose block addresses escape the
;; function, here through a computed-goto jump table in a global variable. A
;; clone would keep loading the original function's block addresses from the
;; table and jump into the original function.
;;
;; Original code looks like:
;;
;; char *alloc() { return new char[10]; }
;;
;; char *interp(int op) {
;;   static void *targets[] = {&&op0, &&op1};
;;   goto *targets[op];
;; op0:
;;   return alloc();
;; op1:
;;   return nullptr;
;; }
;;
;; int main() {
;;   interp(0); // not cold
;;   interp(0); // cold
;; }

; RUN: opt -passes=memprof-context-disambiguation -supports-hot-cold-new \
; RUN:   -pass-remarks=memprof-context-disambiguation %s -S 2>&1 | \
; RUN:   FileCheck %s --implicit-check-not="created clone" \
; RUN:   --implicit-check-not=".memprof."

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@interp.targets = internal unnamed_addr constant [2 x ptr] [ptr blockaddress(@interp, %op0), ptr blockaddress(@interp, %op1)]

define i32 @main() {
entry:
  %a = call ptr @interp(i32 0), !callsite !0
  %b = call ptr @interp(i32 0), !callsite !1
  ret i32 0
}

define internal ptr @interp(i32 %op) noinline {
entry:
  %idx = zext i32 %op to i64
  %slot = getelementptr inbounds [2 x ptr], ptr @interp.targets, i64 0, i64 %idx
  %target = load ptr, ptr %slot, align 8
  indirectbr ptr %target, [label %op0, label %op1]

op0:
  %call = call ptr @alloc(), !callsite !8
  ret ptr %call

op1:
  ret ptr null
}

define internal ptr @alloc() noinline {
entry:
  %call = call noalias noundef nonnull ptr @_Znam(i64 noundef 10) #0, !memprof !2, !callsite !7
  ret ptr %call
}

declare ptr @_Znam(i64)

attributes #0 = { builtin }

!0 = !{i64 100}
!1 = !{i64 200}
!2 = !{!3, !5}
!3 = !{!4, !"notcold"}
!4 = !{i64 1, i64 2, i64 100}
!5 = !{!6, !"cold"}
!6 = !{i64 1, i64 2, i64 200}
!7 = !{i64 1}
!8 = !{i64 2}

;; Both calls in main keep calling the original @interp.
; CHECK-LABEL: define i32 @main()
; CHECK: call ptr @interp(i32 0)
; CHECK: call ptr @interp(i32 0)
