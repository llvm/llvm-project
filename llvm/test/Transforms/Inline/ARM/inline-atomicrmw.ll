; Check that InlineCost accounts for ARM LL/SC atomicrmw expansion and charges
; LoopPenalty only for minsize callers.
;
; RUN: split-file %s %t
; RUN: opt < %t/body.ll -passes=inline -pass-remarks=inline -pass-remarks-missed=inline -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=BASIC --implicit-check-not='not inlined'
; RUN: opt < %t/body.ll -mtriple=thumbv7em-unknown-eabi -codegen-opt-level=2 -passes=inline -pass-remarks=inline -pass-remarks-missed=inline -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=V7EM
; RUN: opt < %t/body.ll -mtriple=thumbv7em-unknown-eabi -codegen-opt-level=0 -passes=inline -pass-remarks=inline -pass-remarks-missed=inline -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=BASIC --implicit-check-not='not inlined'
; RUN: cat %t/body.ll %t/single.ll | opt -mtriple=thumbv7em-unknown-eabi -codegen-opt-level=2 -passes=inline -pass-remarks=inline -pass-remarks-missed=inline -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=BASIC --implicit-check-not='not inlined'
; RUN: opt < %t/body.ll -mtriple=thumbv8m.main-unknown-eabi -codegen-opt-level=2 -passes=inline -pass-remarks=inline -pass-remarks-missed=inline -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=V8M
; RUN: opt < %t/body.ll -mtriple=thumbv6m-unknown-eabi -codegen-opt-level=2 -passes=inline -pass-remarks=inline -pass-remarks-missed=inline -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=BASIC --implicit-check-not='not inlined'
; RUN: opt < %t/body.ll -mtriple=armv7a-unknown-linux-gnueabihf -codegen-opt-level=2 -passes=inline -pass-remarks=inline -pass-remarks-missed=inline -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=V7A

;--- body.ll

define i32 @or_seq_cst(ptr %p, i32 %v) {
  %r = atomicrmw or ptr %p, i32 %v seq_cst, align 4
  ret i32 %r
}

define i32 @or_acq_rel(ptr %p, i32 %v) {
  %r = atomicrmw or ptr %p, i32 %v acq_rel, align 4
  ret i32 %r
}

define i32 @or_acq(ptr %p, i32 %v) {
  %r = atomicrmw or ptr %p, i32 %v acquire, align 4
  ret i32 %r
}

define i32 @or_rel(ptr %p, i32 %v) {
  %r = atomicrmw or ptr %p, i32 %v release, align 4
  ret i32 %r
}

define i32 @or_mono(ptr %p, i32 %v) {
  %r = atomicrmw or ptr %p, i32 %v monotonic, align 4
  ret i32 %r
}

define i32 @xchg_seq_cst(ptr %p, i32 %v) {
  %r = atomicrmw xchg ptr %p, i32 %v seq_cst, align 4
  ret i32 %r
}

define i8 @or_i8(ptr %p, i8 %v) {
  %r = atomicrmw or ptr %p, i8 %v seq_cst, align 1
  ret i8 %r
}

define i16 @or_i16(ptr %p, i16 %v) {
  %r = atomicrmw or ptr %p, i16 %v seq_cst, align 2
  ret i16 %r
}

define i32 @or_unaligned(ptr %p, i32 %v) {
  %r = atomicrmw or ptr %p, i32 %v seq_cst, align 1
  ret i32 %r
}

define ptr @xchg_ptr(ptr %p, ptr %v) {
  %r = atomicrmw xchg ptr %p, ptr %v seq_cst, align 4
  ret ptr %r
}

define float @xchg_f32(ptr %p, float %v) {
  %r = atomicrmw xchg ptr %p, float %v seq_cst, align 4
  ret float %r
}

define float @fadd_f32(ptr %p, float %v) {
  %r = atomicrmw fadd ptr %p, float %v seq_cst, align 4
  ret float %r
}

define i64 @or_i64(ptr %p, i64 %v) {
  %r = atomicrmw or ptr %p, i64 %v seq_cst, align 8
  ret i64 %r
}

define i128 @or_i128(ptr %p, i128 %v) {
  %r = atomicrmw or ptr %p, i128 %v seq_cst, align 16
  ret i128 %r
}

define i32 @two_or_seq_cst(ptr %p, i32 %v) {
  %r1 = atomicrmw or ptr %p, i32 %v seq_cst, align 4
  %r2 = atomicrmw or ptr %p, i32 %r1 seq_cst, align 4
  ret i32 %r2
}

define i32 @sroa_callee(ptr %p, i32 %v) {
  store i32 %v, ptr %p, align 4
  %r = atomicrmw or ptr %p, i32 1 seq_cst, align 4
  ret i32 %r
}

define internal i32 @xchg_single(ptr %p, i32 %v) {
  %r = atomicrmw xchg ptr %p, i32 %v seq_cst, align 4
  ret i32 %r
}

; Default NoTTIImpl, v7E-M -codegen-opt-level=0 (CmpXChg), v7E-M single-thread
; module, and v6-M (libcall) all return TCC_Basic, so all call sites inline.
; BASIC: 'or_seq_cst' inlined into 'caller_minsize' with (cost=-35, threshold=5)
;
; v7E-M (-codegen-opt-level=2): -40 callsite + (4 LL/SC + op (0/1) +
; fences (0/1/2)) * 5 + 25 LoopPenalty.
; V7EM-DAG: 'or_seq_cst' not inlined into 'caller_minsize' because too costly to inline (cost=20, threshold=5)
; V7EM-DAG: 'or_acq_rel' not inlined into 'caller_minsize' because too costly to inline (cost=20, threshold=5)
; V7EM-DAG: 'or_acq' not inlined into 'caller_minsize' because too costly to inline (cost=15, threshold=5)
; V7EM-DAG: 'or_rel' not inlined into 'caller_minsize' because too costly to inline (cost=15, threshold=5)
; V7EM-DAG: 'or_mono' not inlined into 'caller_minsize' because too costly to inline (cost=10, threshold=5)
; V7EM-DAG: 'xchg_seq_cst' not inlined into 'caller_minsize' because too costly to inline (cost=15, threshold=5)
; V7EM-DAG: 'or_i8' not inlined into 'caller_minsize' because too costly to inline (cost=20, threshold=5)
; V7EM-DAG: 'or_i16' not inlined into 'caller_minsize' because too costly to inline (cost=20, threshold=5)
; V7EM-DAG: 'or_unaligned' inlined into 'caller_minsize' with (cost=-35, threshold=5)
; V7EM-DAG: 'xchg_ptr' not inlined into 'caller_minsize' because too costly to inline (cost=15, threshold=5)
; V7EM-DAG: 'xchg_f32' not inlined into 'caller_minsize' because too costly to inline (cost=15, threshold=5)
; FP non-xchg lowers to CmpXChg (not LLSC) and stays unmodeled.
; V7EM-DAG: 'fadd_f32' inlined into 'caller_minsize' with (cost=-35, threshold=5)
; V7EM-DAG: 'or_i64' inlined into 'caller_minsize' with (cost=-35, threshold=5)
; Last-call-to-static bonus (-15000) still outweighs LL/SC cost (15 - 15000).
; V7EM-DAG: 'xchg_single' inlined into 'caller_minsize' with (cost=-14985, threshold=5)
;
; v8-M.main uses ldaex/stlex (no separate fence instructions).
; V8M-DAG: 'or_seq_cst' not inlined into 'caller_minsize' because too costly to inline (cost=10, threshold=5)
; Knife-edge: cost equals threshold (5 == 5), so InlineCost rejects inlining.
; V8M-DAG: 'xchg_seq_cst' not inlined into 'caller_minsize' because too costly to inline (cost=5, threshold=5)
;
; ARMv7-A supports 64-bit LL/SC (ldrexd/strexd), not 128-bit.
; V7A-DAG: 'or_i64' not inlined into 'caller_minsize' because too costly to inline (cost=20, threshold=5)
; V7A-DAG: 'or_i128' inlined into 'caller_minsize' with (cost=-35, threshold=5)
define void @caller_minsize(ptr %p, i32 %v, i8 %b, i16 %h, ptr %q, float %f, i64 %w, i128 %x) minsize {
  call i32 @or_seq_cst(ptr %p, i32 %v)
  call i32 @or_acq_rel(ptr %p, i32 %v)
  call i32 @or_acq(ptr %p, i32 %v)
  call i32 @or_rel(ptr %p, i32 %v)
  call i32 @or_mono(ptr %p, i32 %v)
  call i32 @xchg_seq_cst(ptr %p, i32 %v)
  call i8 @or_i8(ptr %p, i8 %b)
  call i16 @or_i16(ptr %p, i16 %h)
  call i32 @or_unaligned(ptr %p, i32 %v)
  call ptr @xchg_ptr(ptr %p, ptr %q)
  call float @xchg_f32(ptr %p, float %f)
  call float @fadd_f32(ptr %p, float %f)
  call i64 @or_i64(ptr %p, i64 %w)
  call i128 @or_i128(ptr %p, i128 %x)
  call i32 @xchg_single(ptr %p, i32 %v)
  ret void
}

; atomicrmw disables SROA on its pointer operand via visitInstruction():
; -40 callsite + 5 store + 60 atomicrmw = 25 (no SROA savings deducted).
; V7EM-DAG: 'sroa_callee' not inlined into 'caller_sroa' because too costly to inline (cost=25, threshold=5)
define i32 @caller_sroa(i32 %v) minsize {
  %a = alloca i32, align 4
  %r = call i32 @sroa_callee(ptr %a, i32 %v)
  ret i32 %r
}

; Without minsize, LoopPenalty is not charged (two seq_cst LL/SC = 2*35 - 40 = 30 < 75).
; V7EM-DAG: 'two_or_seq_cst' inlined into 'caller_optsize' with (cost=30, threshold=75)
define void @caller_optsize(ptr %p, i32 %v) optsize {
  call i32 @two_or_seq_cst(ptr %p, i32 %v)
  ret void
}

;--- single.ll
!llvm.module.flags = !{!0}
!0 = !{i32 1, !"thread-model", !"single"}
