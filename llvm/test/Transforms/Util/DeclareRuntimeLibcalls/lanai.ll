; REQUIRES: lanai-registered-target
; RUN: opt -S -passes='declare-runtime-libcalls<all>' -mtriple=lanai < %s | FileCheck %s

; Lanai uses fastcc for library functions, which does not support variadic
; functions. Functions without a known signature are declared as variadic.

; CHECK-DAG: declare void @__llvm_deoptimize(...)
; CHECK-DAG: declare void @cabs(...)
; CHECK-DAG: declare fastcc ptr @memcpy(ptr
