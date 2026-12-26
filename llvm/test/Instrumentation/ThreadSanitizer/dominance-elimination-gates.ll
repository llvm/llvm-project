; RUN: split-file %s %t
; RUN: opt -passes=tsan -debug-pass-manager -disable-output < %t/san.ll 2>&1 | FileCheck %s --check-prefix=RUNS
; RUN: opt -passes=tsan -debug-pass-manager -disable-output < %t/nosan.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -tsan-instrument-memory-accesses=0 -debug-pass-manager -disable-output < %t/san.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -tsan-omit-by-dominance=0 -debug-pass-manager -disable-output < %t/san.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -tsan-compound-read-before-write -debug-pass-manager -disable-output < %t/san.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -tsan-distinguish-volatile -debug-pass-manager -disable-output < %t/san.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -debug-pass-manager -disable-output < %t/naked.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -debug-pass-manager -disable-output < %t/disabled.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -debug-pass-manager -disable-output < %t/single.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED
; RUN: opt -passes=tsan -debug-pass-manager -disable-output < %t/writes.ll 2>&1 | FileCheck %s --check-prefix=SKIPPED

; Dominance-based elimination, and the DominatorTree and AA it needs, run only
; on functions whose accesses are instrumented: with sanitize_thread and
; -tsan-instrument-memory-accesses on, and not naked or
; disable_sanitizer_instrumentation. Each of nosan.ll, naked.ll and
; disabled.ll differs from san.ll only in its function attributes. It also
; does not run with -tsan-compound-read-before-write or
; -tsan-distinguish-volatile, whose entry points only a runtime other than
; compiler-rt's implements (KCSAN), nor on a function with a single access to
; instrument (single.ll) or with no read to instrument (writes.ll): only a
; read is omitted.

; RUNS:        Running pass: ThreadSanitizerPass on f
; RUNS:        Running analysis: DominatorTreeAnalysis on f
; RUNS:        Running analysis: AAManager on f
; SKIPPED:     Running pass: ThreadSanitizerPass on f
; SKIPPED-NOT: Running analysis: DominatorTreeAnalysis
; SKIPPED-NOT: Running analysis: AAManager

;--- san.ll
@g = global i32 0, align 4

define void @f() sanitize_thread {
entry:
  store i32 1, ptr @g, align 4
  %v = load i32, ptr @g, align 4
  ret void
}

;--- nosan.ll
@g = global i32 0, align 4

define void @f() {
entry:
  store i32 1, ptr @g, align 4
  %v = load i32, ptr @g, align 4
  ret void
}

;--- naked.ll
@g = global i32 0, align 4

define void @f() sanitize_thread naked {
entry:
  store i32 1, ptr @g, align 4
  %v = load i32, ptr @g, align 4
  ret void
}

;--- disabled.ll
@g = global i32 0, align 4

define void @f() sanitize_thread disable_sanitizer_instrumentation {
entry:
  store i32 1, ptr @g, align 4
  %v = load i32, ptr @g, align 4
  ret void
}

;--- single.ll
@g = global i32 0, align 4

define void @f() sanitize_thread {
entry:
  store i32 1, ptr @g, align 4
  ret void
}

;--- writes.ll
@g = global i32 0, align 4

define void @f() sanitize_thread {
entry:
  store i32 1, ptr @g, align 4
  store i32 2, ptr @g, align 4
  ret void
}
