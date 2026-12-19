; RUN: llc -mtriple=armv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -O2 -o - %s | FileCheck %s

; r9 is the incoming static-base register when PIC data is not text-relative, so
; ordinary register allocation must not use it even in a register-pressure-heavy
; function that does not reference data.

define i32 @pressure(i32 %a0, i32 %a1, i32 %a2, i32 %a3, i32 %a4, i32 %a5,
                     i32 %a6, i32 %a7, i32 %a8, i32 %a9, i32 %a10,
                     i32 %a11) {
entry:
  %s0 = add i32 %a0, %a1
  %s1 = add i32 %a2, %a3
  %s2 = add i32 %a4, %a5
  %s3 = add i32 %a6, %a7
  %s4 = add i32 %a8, %a9
  %s5 = add i32 %a10, %a11
  %p0 = mul i32 %s0, %s3
  %p1 = mul i32 %s1, %s4
  %p2 = mul i32 %s2, %s5
  %x = xor i32 %p0, %p1
  %r0 = add i32 %x, %p2
  %r1 = add i32 %r0, %s0
  %r2 = add i32 %r1, %s1
  %r3 = add i32 %r2, %s2
  %r4 = add i32 %r3, %s3
  %r5 = add i32 %r4, %s4
  %r6 = add i32 %r5, %s5
  ret i32 %r6
}

; CHECK-LABEL: pressure:
; CHECK-NOT: r9
; CHECK: .fnend
