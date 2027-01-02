; Check that the irsymtab rebuilt for bitcode from another producer includes
; _GLOBAL_OFFSET_TABLE_ for the large code model, so it matches the symbol
; table that LTO builds from the materialized module. They used to differ,
; which hit an assertion in LTO::addRegularLTO.

; RUN: llvm-as %s -o %t.o
; RUN: env LLVM_OVERRIDE_PRODUCER=consumer llvm-lto2 dump-symtab %t.o | FileCheck %s --check-prefix=SYMTAB
; RUN: env LLVM_OVERRIDE_PRODUCER=consumer llvm-lto2 run -r %t.o,_start,px -r %t.o,_GLOBAL_OFFSET_TABLE_, %t.o -o %t.s
; RUN: llvm-objdump --no-print-imm-hex -d %t.s.0 | FileCheck %s

; SYMTAB: D------X _start
; SYMTAB-NEXT: DU------ _GLOBAL_OFFSET_TABLE_

target triple = "x86_64-unknown-linux-gnu"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

!llvm.module.flags = !{!0}

!0 = !{i32 1, !"Code Model", i32 4}

@data = internal constant [0 x i32] []

define ptr @_start() nounwind readonly {
entry:
; CHECK-LABEL: <_start>:
; CHECK: movabsq $0, %rax
    ret ptr @data
}
