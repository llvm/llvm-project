; RUN: rm -rf %t && mkdir %t
; RUN: opt -module-summary -passes=assign-sections-to-globals %s -o %t/input.bc
; RUN: llvm-lto2 run %t/input.bc -O0 -r %t/input.bc,foo,pxofoo -r %t/input.bc,g,pxobar -r %t/input.bc,unused_local,p -o %t/linked.o -select-save-temps=precodegen -include-local-symbols
; RUN: llvm-objdump --syms %t/linked.o.0 | FileCheck %s --implicit-check-not=unused_local
; RUN: opt -S %t/linked.o.0.5.precodegen.bc | FileCheck --check-prefix=IR --implicit-check-not=@unused_local %s

; CHECK: 0000000000000000 l O .bss^^{{.*}}input.bc 0000000000000004 g
; CHECK: 0000000000000000 g F .text^^{{.*}}input.bc 0000000000000008 foo

; IR: @g = internal global i32 0, section ".bss^^{{.*}}", !guid !0 #0
; IR: define ptr @foo() #1 section ".text^^{{.*}}" !guid !2 {
; IR: attributes #0 = { "linker_output_section"="bar" }
; IR: attributes #1 = { "linker_output_section"="foo" }
; IR-NOT: @unused_local

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@g = internal global i32 0

define ptr @foo(){
  ret ptr @g
}

define internal void @unused_local() {
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"ThinLTO", i32 0}
