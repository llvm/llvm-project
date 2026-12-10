; RUN: llc < %s -mtriple=x86_64_lfi -verify-machineinstrs -filetype=obj -o /dev/null
; RUN: llc < %s -mtriple=x86_64_lfi -verify-machineinstrs | FileCheck %s --implicit-check-not=%%r11 --implicit-check-not=%%r14 --implicit-check-not=%%r15

; Check that setjmp on x86_64_lfi does not save and restore reserved registers
; %r11 (scratch), %r14 (sandbox base) and %r15 (context register).

@buf = internal global [5 x ptr] zeroinitializer, align 16

declare i32 @llvm.eh.sjlj.setjmp(ptr)
declare void @llvm.eh.sjlj.longjmp(ptr)

define i32 @test_setjmp() {
; CHECK-LABEL: test_setjmp:
; CHECK:       pushq %rbp
; CHECK:       pushq %r13
; CHECK:       pushq %r12
; CHECK:       pushq %rbx
; CHECK:       #EH_SjLj_Setup
; CHECK:       popq %rbx
; CHECK:       popq %r12
; CHECK:       popq %r13
; CHECK:       popq %rbp
entry:
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret i32 %0
}

define void @test_longjmp() {
; CHECK-LABEL: test_longjmp:
; CHECK:       jmpq *
entry:
  call void @llvm.eh.sjlj.longjmp(ptr @buf)
  unreachable
}

; Also check that base pointer restoration offset accounts for R14/R15 not being spilled.
define i32 @test_setjmp_baseptr(i64 %n) {
; CHECK-LABEL: test_setjmp_baseptr:
; CHECK:       movq %rsp, -32(%rbp)
; CHECK:       #EH_SjLj_Setup
; CHECK:       movq -32(%rbp), %rbx
entry:
  %q = alloca i8, align 64
  %s = alloca i8, i64 %n, align 1
  %t = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret i32 %t
}

; The reserved registers must not be saved or restored by other calling
; conventions either, e.g. the cold calling convention which is used by
; hot/cold splitting and partial inlining.
define coldcc i32 @test_setjmp_coldcc(i64 %n) {
; CHECK-LABEL: test_setjmp_coldcc:
; CHECK:       movq %rsp, [[COLD_SLOT:-[0-9]+]](%rbp)
; CHECK:       #EH_SjLj_Setup
; CHECK:       movq [[COLD_SLOT]](%rbp), %rbx
entry:
  %q = alloca i8, align 64
  %s = alloca i8, i64 %n, align 1
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret i32 %0
}

; These conventions can initialize the CSR list during argument or return
; lowering. Base pointer restoration must use the filtered list in that case.
define preserve_mostcc i32 @test_setjmp_preserve_most(i64 %n) {
; CHECK-LABEL: test_setjmp_preserve_most:
; CHECK:       movq %rsp, [[MOST_SLOT:-[0-9]+]](%rbp)
; CHECK:       #EH_SjLj_Setup
; CHECK:       movq [[MOST_SLOT]](%rbp), %rbx
entry:
  %q = alloca i8, align 64
  %s = alloca i8, i64 %n, align 1
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret i32 %0
}

define preserve_allcc i32 @test_setjmp_preserve_all(i64 %n) {
; CHECK-LABEL: test_setjmp_preserve_all:
; CHECK:       movq %rsp, [[ALL_SLOT:-[0-9]+]](%rbp)
; CHECK:       #EH_SjLj_Setup
; CHECK:       movq [[ALL_SLOT]](%rbp), %rbx
entry:
  %q = alloca i8, align 64
  %s = alloca i8, i64 %n, align 1
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret i32 %0
}

define x86_regcallcc i32 @test_setjmp_regcall(i64 %n) {
; CHECK-LABEL: test_setjmp_regcall:
; CHECK:       movq %rsp, [[REGCALL_SLOT:-[0-9]+]](%rbp)
; CHECK:       #EH_SjLj_Setup
; CHECK:       movq [[REGCALL_SLOT]](%rbp), %rbx
entry:
  %q = alloca i8, align 64
  %s = alloca i8, i64 %n, align 1
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret i32 %0
}

define anyregcc void @test_setjmp_anyreg() {
; CHECK-LABEL: test_setjmp_anyreg:
entry:
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret void
}

define i32 @test_setjmp_nocsr(i64 %n) #0 {
; CHECK-LABEL: test_setjmp_nocsr:
; CHECK:       movq %rsp, [[NOCSR_SLOT:-[0-9]+]](%rbp)
; CHECK:       #EH_SjLj_Setup
; CHECK:       movq [[NOCSR_SLOT]](%rbp), %rbx
entry:
  %q = alloca i8, align 64
  %s = alloca i8, i64 %n, align 1
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret i32 %0
}

define swifttailcc void @test_setjmp_swifttail(ptr swifterror %err) {
; CHECK-LABEL: test_setjmp_swifttail:
entry:
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret void
}

define swiftcc void @test_setjmp_swift(ptr swifterror %err) {
; CHECK-LABEL: test_setjmp_swift:
entry:
  %0 = call i32 @llvm.eh.sjlj.setjmp(ptr @buf)
  ret void
}

attributes #0 = { "no_caller_saved_registers" }
