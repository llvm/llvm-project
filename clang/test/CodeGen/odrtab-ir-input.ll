; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-obj \
; RUN:   -fodr-type-check -o /dev/null -x ir %s

; ODR instrumentation must not require a preprocessor when consuming LLVM IR.

define void @f() {
  ret void
}
