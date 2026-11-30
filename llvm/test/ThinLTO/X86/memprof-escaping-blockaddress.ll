;; Check that the ThinLTO thin link doesn't clone a function whose block
;; addresses escape the function, here through a computed-goto jump table in a
;; global variable. ModuleSummaryAnalysis marks such a function with
;; hasEscapingBlockAddress. A clone would keep loading the original function's
;; block addresses from the table and jump into the original function.
;;
;; Also check that a function marked notEligibleToImport for another reason
;; (here, a local function with an explicit section) IS still cloned.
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

; RUN: opt -thinlto-bc %s >%t.o
; RUN: llvm-dis %t.o -o - | FileCheck %s --check-prefix=SUMMARY
; RUN: llvm-lto2 run %t.o -enable-memprof-context-disambiguation \
; RUN:   -supports-hot-cold-new \
; RUN:   -r=%t.o,main,plx \
; RUN:   -r=%t.o,_Znam, \
; RUN:   -pass-remarks=memprof-context-disambiguation -save-temps \
; RUN:   -o %t.out 2>&1 | FileCheck %s \
; RUN:   --implicit-check-not="created clone interp"
; RUN: llvm-dis %t.out.1.4.opt.bc -o - | FileCheck %s --check-prefix=IR \
; RUN:   --implicit-check-not="@interp.memprof."

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@interp.targets = internal unnamed_addr constant [2 x ptr] [ptr blockaddress(@interp, %op0), ptr blockaddress(@interp, %op1)]

define i32 @main() {
entry:
  %a = call ptr @interp(i32 0), !callsite !0
  %b = call ptr @interp(i32 0), !callsite !1
  %c = call ptr @safe_section(), !callsite !9
  %d = call ptr @safe_section(), !callsite !10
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

define internal ptr @safe_section() noinline section "my_section" {
entry:
  %call = call noalias noundef nonnull ptr @_Znam(i64 noundef 10) #0, !memprof !11, !callsite !16
  ret ptr %call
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
!9 = !{i64 300}
!10 = !{i64 400}
!11 = !{!12, !14}
!12 = !{!13, !"notcold"}
!13 = !{i64 3, i64 300}
!14 = !{!15, !"cold"}
!15 = !{i64 3, i64 400}
!16 = !{i64 3}

; SUMMARY-DAG: gv: (name: "interp", summaries: (function: ({{.*}}notEligibleToImport: 1{{.*}}hasEscapingBlockAddress: 1)
; SUMMARY-DAG: gv: (name: "safe_section", summaries: (function: ({{.*}}notEligibleToImport: 1{{.*}}hasEscapingBlockAddress: 0)

; CHECK: created clone safe_section.memprof.1

;; Both calls in main to @interp keep calling the original @interp, while
;; @safe_section is still cloned even though it is notEligibleToImport.
; IR-LABEL: define {{.*}} @main()
; IR: call {{.*}}@interp(
; IR: call {{.*}}@interp(
; IR: call {{.*}}@safe_section()
; IR: call {{.*}}@safe_section.memprof.1()
