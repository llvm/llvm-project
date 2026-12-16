; Check that a function containing an asm goto (callbr) is marked as not
; eligible for import when the module has locals in llvm.used/compiler.used,
; the same as a function with a plain inline asm call. The asm may reference
; the local, and importing the function would leave that reference dangling.

; RUN: opt -module-summary %s -S -o - | FileCheck %s

; CHECK-DAG: ^{{[0-9]+}} = gv: (name: "call_plain", {{.*}}notEligibleToImport: 1
; CHECK-DAG: ^{{[0-9]+}} = gv: (name: "call_goto", {{.*}}notEligibleToImport: 1
; CHECK-DAG: ^{{[0-9]+}} = gv: (name: "no_asm", {{.*}}notEligibleToImport: 0

target triple = "x86_64-unknown-linux-gnu"

@secret = internal global i32 42, align 4
@llvm.compiler.used = appending global [1 x ptr] [ptr @secret], section "llvm.metadata"

define i32 @call_plain() {
entry:
  %v = call i32 asm "movl secret(%rip), $0", "=r"()
  ret i32 %v
}

define i32 @call_goto() {
entry:
  %v = callbr i32 asm "movl secret(%rip), $0", "=r,!i"()
          to label %ft [label %lab]
ft:
  ret i32 %v
lab:
  ret i32 7
}

define i32 @no_asm() {
entry:
  ret i32 0
}
