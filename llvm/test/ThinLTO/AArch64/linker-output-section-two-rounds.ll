; Verify that section suffixes are not appended twice across two ThinLTO rounds.
; RUN: mkdir -p %t
; RUN: opt -module-hash -module-summary %s -o %t/input.bc
; RUN: llvm-lto2 run %t/input.bc -o %t/out -r %t/input.bc,f,pxosection \
; RUN:   -codegen-data-thinlto-two-rounds
; RUN: llvm-objdump -h %t/out.1 | FileCheck %s

; CHECK: .text.custom^^{{[^[:space:]^]+}}input.bc{{[[:space:]]}}

target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

define void @f() section ".text.custom" {
  ret void
}
