; REQUIRES: x86-registered-target

; Every partition must get llvm.used and llvm.compiler.used. A global that a
; list names is only retained (for example with SHF_GNU_RETAIN on ELF) in a
; module whose own list names it, so the globals that land in the other
; partition must still be named by that partition's list.

; RUN: llvm-split -o %t %s
; RUN: llvm-dis -o - %t0 | FileCheck --check-prefix=CHECK0 %s
; RUN: llvm-dis -o - %t1 | FileCheck --check-prefix=CHECK1 %s
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -o - %t0 | FileCheck --check-prefix=ASM0 %s
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -o - %t1 | FileCheck --check-prefix=ASM1 %s

; CHECK0-DAG: @a = hidden constant i32 1, section "keep"
; CHECK0-DAG: @e = external hidden constant i32
; CHECK0-DAG: @c = hidden global i32 3
; CHECK0-DAG: @x = external hidden global i32
; CHECK0-DAG: @llvm.used = appending global [2 x ptr] [ptr @a, ptr @e], section "llvm.metadata"
; CHECK0-DAG: @llvm.compiler.used = appending global [2 x ptr] [ptr @c, ptr @x], section "llvm.metadata"

; CHECK1-DAG: @a = external hidden constant i32
; CHECK1-DAG: @e = hidden constant i32 2, section "keep"
; CHECK1-DAG: @c = external hidden global i32
; CHECK1-DAG: @x = hidden global i32 4
; CHECK1-DAG: @llvm.used = appending global [2 x ptr] [ptr @a, ptr @e], section "llvm.metadata"
; CHECK1-DAG: @llvm.compiler.used = appending global [2 x ptr] [ptr @c, ptr @x], section "llvm.metadata"

; ASM0: .section keep,"aR",@progbits
; ASM0-NEXT: .globl a
; ASM1: .section keep,"aR",@progbits
; ASM1-NEXT: .globl e

@a = internal constant i32 1, section "keep"
@e = internal constant i32 2, section "keep"
@c = internal global i32 3
@x = internal global i32 4

@llvm.used = appending global [2 x ptr] [ptr @a, ptr @e], section "llvm.metadata"
@llvm.compiler.used = appending global [2 x ptr] [ptr @c, ptr @x], section "llvm.metadata"
