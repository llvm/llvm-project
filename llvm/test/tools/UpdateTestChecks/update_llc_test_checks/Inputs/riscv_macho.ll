; RUN: llc -mtriple=riscv32-apple-none-macho < %s | FileCheck %s
; RUN: llc -mtriple=riscv32-apple-firmware-macho < %s | FileCheck %s
; RUN: llc -mtriple=riscv32-apple-firmware < %s | FileCheck %s

define i32 @add(i32 %a, i32 %b) nounwind {
  %c = add i32 %a, %b
  ret i32 %c
}

define i32 @call(i32 %a) nounwind {
  %r = call i32 @add(i32 %a, i32 1)
  ret i32 %r
}
