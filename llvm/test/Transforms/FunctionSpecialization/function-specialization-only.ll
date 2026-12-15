; RUN: opt -passes="ipsccp<func-spec>" -force-specialization -S < %s | FileCheck %s --check-prefixes=CHECK,FULL
; RUN: opt -passes="ipsccp<func-spec-only>" -force-specialization -S < %s | FileCheck %s --check-prefixes=CHECK,ONLY --implicit-check-not=llvm.ssa.copy
; RUN: opt -passes='function(require<domtree>,require<postdomtree>),ipsccp<func-spec-only>,function(verify<domtree>)' -force-specialization -disable-output %s
; RUN: not opt -passes='ipsccp<func-spec-only;no-func-spec>' -disable-output %s 2>&1 | FileCheck %s --check-prefix=CONFLICT
; RUN: not opt -passes='ipsccp<no-func-spec;func-spec-only>' -disable-output %s 2>&1 | FileCheck %s --check-prefix=CONFLICT

; CONFLICT: IPSCCP pass parameters 'func-spec-only' and 'no-func-spec' conflict

; Check that ipsccp<func-spec-only> specializes @foo and redirects the call
; sites like the full pass, but does not touch anything else: the full pass
; zaps the unused return value of @baz and folds it into @bar.

target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"

declare i32 @getValue()
declare i1 @getCond()

; CHECK-LABEL: define dso_local {{.*}}i32 @bar(
; CHECK:         %retval.1 = call i32 @foo.specialized.1(i1 true)
; CHECK-NEXT:    %retval.2 = call i32 @foo.specialized.2(i1 false)
; CHECK-NEXT:    %retval = add nsw i32 %retval.1, %retval.2
; CHECK-NEXT:    %baz = call i32 @baz(i32 7)
; FULL-NEXT:     %res = add nsw i32 %retval, 8
; ONLY-NEXT:     %res = add nsw i32 %retval, %baz
define dso_local i32 @bar(i32 %x, i32 %y) {
entry:
  %retval.1 = call i32 @foo(i1 1)
  %retval.2 = call i32 @foo(i1 0)
  %retval = add nsw i32 %retval.1, %retval.2
  %baz = call i32 @baz(i32 7)
  %res = add nsw i32 %retval, %baz
  ret i32 %res
}

; CHECK-LABEL: define internal i32 @baz(
; FULL-NEXT:     ret i32 poison
; ONLY-NEXT:     %r = add i32 %a, 1
; ONLY-NEXT:     ret i32 %r
define internal i32 @baz(i32 %a) {
  %r = add i32 %a, 1
  ret i32 %r
}

; The branch on %break_cond is folded in both clones, in both modes.
; CHECK-LABEL: define internal i32 @foo.specialized.1(
; CHECK:         %cond.end = call i1 @getCond()
; CHECK-NEXT:    br i1 %cond.end,
; CHECK:         %cond2.end = call i1 @getCond()
; CHECK-NEXT:    br i1 %cond2.end,
; CHECK-NOT:     br i1
; CHECK-LABEL: define internal i32 @foo.specialized.2(
; CHECK-NOT:     br i1
define internal i32 @foo(i1 %break_cond) {
entry:
  br label %loop.entry

loop.entry:
  br label %loop2.entry

loop2.entry:
  br label %loop2.body

loop2.body:
  %value = call i32 @getValue()
  br i1 %break_cond, label %loop2.end, label %return

loop2.end:
  %cond.end = call i1 @getCond()
  br i1 %cond.end, label %loop2.entry, label %loop.end

loop.end:
  %cond2.end = call i1 @getCond()
  br i1 %cond2.end, label %loop.entry, label %return

return:
  ret i32 %value
}
