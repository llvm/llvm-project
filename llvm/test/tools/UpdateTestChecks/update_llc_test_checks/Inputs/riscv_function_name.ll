; Check that we accept functions with '$' in the name.

; RUN: llc -mtriple=riscv32-unknown-linux < %s | FileCheck %s
; RUN: llc -mtriple=riscv32-apple-none-macho < %s | FileCheck %s --check-prefix=MACHO
; RUN: llc -mtriple=riscv32-apple-macho < %s | FileCheck %s --check-prefix=MACHO32
; RUN: llc -mtriple=riscv64-apple-none-macho < %s | FileCheck %s --check-prefix=MACHO64

define hidden i32 @"_Z54bar$ompvariant$bar"() {
entry:
  ret i32 2
}
