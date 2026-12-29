; NOTE: This test is derived from the following C source. With LTO + a linker
; script the linker records the output section each function is mapped to as the
; "linker_output_section" attribute.
;
; same_out_0/1 are in different input sections but map to one output section, so
; they are outlined together. diff_out maps elsewhere and is not grouped with
; them. no_attr_0/1 carry no attribute and fall back to their shared input
; section.
;
; Each function uses this body:
;   a = ((a + 100) & 255) + 100;
;   return a ^ b;

; RUN: llc -mtriple=riscv32 -enable-machine-outliner=always -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=riscv64 -enable-machine-outliner=always -verify-machineinstrs < %s | FileCheck %s

; The two functions sharing an output section are outlined together even though
; their input sections differ.
define i32 @same_out_0(i32 %a, i32 %b) noinline nounwind #0 section ".text.same_out_0" {
; CHECK: .section .text.same_out_0,"ax",@progbits
; CHECK-LABEL: same_out_0:
; CHECK: tail OUTLINED_FUNCTION_[[HOT:[0-9_]+]]
  %a0 = add i32 %a, 100
  %a1 = and i32 %a0, 255
  %a2 = add i32 %a1, 100
  %result = xor i32 %a2, %b
  ret i32 %result
}

define i32 @same_out_1(i32 %a, i32 %b) noinline nounwind #0 section ".text.same_out_1" {
; CHECK: .section .text.same_out_1,"ax",@progbits
; CHECK-LABEL: same_out_1:
; CHECK: tail OUTLINED_FUNCTION_[[HOT]]
  %a0 = add i32 %a, 100
  %a1 = and i32 %a0, 255
  %a2 = add i32 %a1, 100
  %result = xor i32 %a2, %b
  ret i32 %result
}

; A different output section must not be grouped with the pair above.
define i32 @diff_out(i32 %a, i32 %b) noinline nounwind #1 section ".text.diff_out" {
; CHECK: .section .text.diff_out,"ax",@progbits
; CHECK-LABEL: diff_out:
; CHECK-NOT: tail OUTLINED_FUNCTION_
  %a0 = add i32 %a, 100
  %a1 = and i32 %a0, 255
  %a2 = add i32 %a1, 100
  %result = xor i32 %a2, %b
  ret i32 %result
}

; No attribute: the input section is used, and these two share it.
define i32 @no_attr_0(i32 %a, i32 %b) noinline nounwind section ".text.shared" {
; CHECK: .section .text.shared,"ax",@progbits
; CHECK-LABEL: no_attr_0:
; CHECK: tail OUTLINED_FUNCTION_[[SHARED:[0-9_]+]]
  %a0 = add i32 %a, 100
  %a1 = and i32 %a0, 255
  %a2 = add i32 %a1, 100
  %result = xor i32 %a2, %b
  ret i32 %result
}

define i32 @no_attr_1(i32 %a, i32 %b) noinline nounwind section ".text.shared" {
; CHECK-LABEL: no_attr_1:
; CHECK: tail OUTLINED_FUNCTION_[[SHARED]]
  %a0 = add i32 %a, 100
  %a1 = and i32 %a0, 255
  %a2 = add i32 %a1, 100
  %result = xor i32 %a2, %b
  ret i32 %result
}

attributes #0 = { "linker_output_section"="out_hot" }
attributes #1 = { "linker_output_section"="out_cold" }

; Each outlined function is placed in the input section of its first candidate.
; The hot candidates use different input sections, but both map to out_hot, so
; either input section keeps the outlined function with all of its callers.
; The no_attr candidates share one input section.
; CHECK: .section .text.same_out_0,"ax",@progbits
; CHECK: OUTLINED_FUNCTION_[[HOT]]:
; CHECK: .section .text.shared,"ax",@progbits
; CHECK: OUTLINED_FUNCTION_[[SHARED]]:
