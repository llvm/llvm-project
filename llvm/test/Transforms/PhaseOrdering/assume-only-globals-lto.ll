; RUN: split-file %s %t
; RUN: opt -passes='lto-pre-link<O2>' %t/f.ll -o %t/f.bc
; RUN: opt -passes='lto-pre-link<O2>' %t/g.ll -o %t/g.bc
; RUN: llvm-dis %t/f.bc -o - | FileCheck %s --check-prefix=PRELINK
; RUN: llvm-link %t/f.bc %t/g.bc | opt -passes='lto<O2>' -S | FileCheck %s --check-prefix=LTO

; An assumption on a global that is otherwise unused in its module is kept
; before the link, since inlining across modules can still make use of it, and
; dropped with the global after the link.
;
; f.c: static const long lim[] = {10, 20};
;      int f(long *p, int i) { __builtin_assume(*p != lim[i]); return *p == 10; }
; g.c: int f(long *p, int i);
;      int g(long *p) { return f(p, 0); }

; PRELINK: @lim = internal
; PRELINK-LABEL: define {{.*}} @f(
; PRELINK: call void @llvm.assume(

; LTO-NOT: @lim =
; LTO-LABEL: define {{.*}} @f(
; LTO-NOT: call void @llvm.assume(
; LTO-LABEL: define {{.*}} @g(
; LTO-NEXT: entry:
; LTO-NEXT: ret i32 0

;--- f.ll
@lim = internal constant [2 x i64] [i64 10, i64 20], align 16

define i32 @f(ptr noundef %p, i32 noundef %i) {
entry:
  %v = load i64, ptr %p, align 8
  %idx = sext i32 %i to i64
  %gep = getelementptr inbounds [2 x i64], ptr @lim, i64 0, i64 %idx
  %l = load i64, ptr %gep, align 8
  %cmp = icmp ne i64 %v, %l
  call void @llvm.assume(i1 %cmp)
  %eq = icmp eq i64 %v, 10
  %r = zext i1 %eq to i32
  ret i32 %r
}

declare void @llvm.assume(i1 noundef)

;--- g.ll
declare i32 @f(ptr noundef, i32 noundef)

define i32 @g(ptr noundef %p) {
entry:
  %call = call i32 @f(ptr noundef %p, i32 noundef 0)
  ret i32 %call
}
