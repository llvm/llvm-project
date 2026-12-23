; RUN: llc -mtriple=armv7-linux < %s -o - | FileCheck -check-prefix=LINUX %s
; RUN: llc -mtriple=thumbv7-windows-msvc -mattr=+thumb-mode < %s -o - | FileCheck -check-prefix=WINDOWS %s

define double @testExp(double %val, i32 %a) {
; LINUX:    b ldexp{{$}}
; WINDOWS:  b.w ldexp{{$}}
entry:
  %call = tail call double @ldexp(double %val, i32 %a)
  ret double %call
}

declare double @ldexp(double, i32) memory(none)

define double @testExpIntrinsic(double %val, i32 %a) {
; LINUX:    b ldexp{{$}}
; WINDOWS:  b.w ldexp{{$}}
entry:
  %call = tail call double @llvm.ldexp.f64(double %val, i32 %a)
  ret double %call
}

define float @testExpf(float %val, i32 %a) {
; LINUX:    b ldexpf
; WINDOWS:  b.w ldexpf
entry:
  %call = tail call float @ldexpf(float %val, i32 %a)
  ret float %call
}

define float @testExpfIntrinsic(float %val, i32 %a) {
; LINUX:    b ldexpf
; WINDOWS:  bl ldexp{{$}}
entry:
  %call = tail call float @llvm.ldexp.f32(float %val, i32 %a)
  ret float %call
}

declare float @ldexpf(float, i32) memory(none)

define half @testExpf16(half %val, i32 %a) {
; LINUX: bl ldexpf
; WINDOWS: bl ldexp{{$}}
entry:
  %0 = tail call half @llvm.ldexp.f16.i32(half %val, i32 %a)
  ret half %0
}

declare half @llvm.ldexp.f16.i32(half, i32) memory(none)

define fp128 @testExpf128(fp128 %val, i32 %a) {
; LINUX-LABEL: testExpf128:
; LINUX:       @ %bb.0: @ %entry
; LINUX-NEXT:    push {r4, r5, r6, r7, r8, r9, r10, r11, lr}
; LINUX-NEXT:    sub sp, sp, #68
; LINUX-NEXT:    movw r9, #0
; LINUX-NEXT:    mov r8, #0
; LINUX-NEXT:    movt r9, #32766
; LINUX-NEXT:    str r8, [sp]
; LINUX-NEXT:    str r8, [sp, #4]
; LINUX-NEXT:    mov r6, r0
; LINUX-NEXT:    str r8, [sp, #8]
; LINUX-NEXT:    mov r5, r1
; LINUX-NEXT:    str r9, [sp, #12]
; LINUX-NEXT:    mov r7, r2
; LINUX-NEXT:    str r0, [sp, #28] @ 4-byte Spill
; LINUX-NEXT:    mov r4, r3
; LINUX-NEXT:    str r1, [sp, #32] @ 4-byte Spill
; LINUX-NEXT:    str r2, [sp, #24] @ 4-byte Spill
; LINUX-NEXT:    str r3, [sp, #20] @ 4-byte Spill
; LINUX-NEXT:    bl __multf3
; LINUX-NEXT:    str r0, [sp, #64] @ 4-byte Spill
; LINUX-NEXT:    str r1, [sp, #60] @ 4-byte Spill
; LINUX-NEXT:    str r2, [sp, #56] @ 4-byte Spill
; LINUX-NEXT:    str r3, [sp, #52] @ 4-byte Spill
; LINUX-NEXT:    str r8, [sp]
; LINUX-NEXT:    str r8, [sp, #4]
; LINUX-NEXT:    str r8, [sp, #8]
; LINUX-NEXT:    str r9, [sp, #12]
; LINUX-NEXT:    bl __multf3
; LINUX-NEXT:    str r0, [sp, #48] @ 4-byte Spill
; LINUX-NEXT:    mov r0, #7471104
; LINUX-NEXT:    str r1, [sp, #44] @ 4-byte Spill
; LINUX-NEXT:    mov r1, r5
; LINUX-NEXT:    str r2, [sp, #40] @ 4-byte Spill
; LINUX-NEXT:    mov r2, r7
; LINUX-NEXT:    str r3, [sp, #36] @ 4-byte Spill
; LINUX-NEXT:    mov r3, r4
; LINUX-NEXT:    str r0, [sp, #12]
; LINUX-NEXT:    mov r0, r6
; LINUX-NEXT:    str r8, [sp]
; LINUX-NEXT:    str r8, [sp, #4]
; LINUX-NEXT:    str r8, [sp, #8]
; LINUX-NEXT:    bl __multf3
; LINUX-NEXT:    mov r9, r0
; LINUX-NEXT:    mov r0, #7471104
; LINUX-NEXT:    str r0, [sp, #12]
; LINUX-NEXT:    mov r0, r9
; LINUX-NEXT:    mov r7, r1
; LINUX-NEXT:    mov r10, r2
; LINUX-NEXT:    mov r11, r3
; LINUX-NEXT:    str r8, [sp]
; LINUX-NEXT:    str r8, [sp, #4]
; LINUX-NEXT:    str r8, [sp, #8]
; LINUX-NEXT:    bl __multf3
; LINUX-NEXT:    ldr r4, [sp, #104]
; LINUX-NEXT:    movw r5, #16616
; LINUX-NEXT:    movw r6, #32885
; LINUX-NEXT:    movt r5, #65535
; LINUX-NEXT:    cmp r4, r5
; LINUX-NEXT:    movt r6, #65535
; LINUX-NEXT:    movgt r5, r4
; LINUX-NEXT:    cmp r4, r6
; LINUX-NEXT:    movhs r1, r7
; LINUX-NEXT:    movw r7, #16269
; LINUX-NEXT:    add r7, r4, r7
; LINUX-NEXT:    movw r6, #32538
; LINUX-NEXT:    addlo r7, r5, r6
; LINUX-NEXT:    movw r6, #49154
; LINUX-NEXT:    movt r6, #65535
; LINUX-NEXT:    movhs r0, r9
; LINUX-NEXT:    movhs r2, r10
; LINUX-NEXT:    movhs r3, r11
; LINUX-NEXT:    cmp r4, r6
; LINUX-NEXT:    ldr r6, [sp, #20] @ 4-byte Reload
; LINUX-NEXT:    ldr r5, [sp, #52] @ 4-byte Reload
; LINUX-NEXT:    movge r7, r4
; LINUX-NEXT:    str r8, [sp, #8]
; LINUX-NEXT:    movw r12, #32766
; LINUX-NEXT:    movge r3, r6
; LINUX-NEXT:    ldr r6, [sp, #24] @ 4-byte Reload
; LINUX-NEXT:    str r8, [sp, #4]
; LINUX-NEXT:    movw lr, #16383
; LINUX-NEXT:    str r8, [sp]
; LINUX-NEXT:    movge r2, r6
; LINUX-NEXT:    ldr r6, [sp, #28] @ 4-byte Reload
; LINUX-NEXT:    ldr r8, [sp, #36] @ 4-byte Reload
; LINUX-NEXT:    ldr r9, [sp, #40] @ 4-byte Reload
; LINUX-NEXT:    movge r0, r6
; LINUX-NEXT:    ldr r6, [sp, #32] @ 4-byte Reload
; LINUX-NEXT:    ldr r10, [sp, #44] @ 4-byte Reload
; LINUX-NEXT:    ldr r11, [sp, #48] @ 4-byte Reload
; LINUX-NEXT:    movge r1, r6
; LINUX-NEXT:    movw r6, #49149
; LINUX-NEXT:    cmp r4, r6
; LINUX-NEXT:    movlt r6, r4
; LINUX-NEXT:    cmp r4, r12
; LINUX-NEXT:    movls r8, r5
; LINUX-NEXT:    ldr r5, [sp, #56] @ 4-byte Reload
; LINUX-NEXT:    movls r9, r5
; LINUX-NEXT:    ldr r5, [sp, #60] @ 4-byte Reload
; LINUX-NEXT:    movls r10, r5
; LINUX-NEXT:    ldr r5, [sp, #64] @ 4-byte Reload
; LINUX-NEXT:    movls r11, r5
; LINUX-NEXT:    sub r5, r4, lr
; LINUX-NEXT:    subhi r5, r6, r12
; LINUX-NEXT:    cmp r4, #16384
; LINUX-NEXT:    movlt r5, r7
; LINUX-NEXT:    add r7, r5, lr
; LINUX-NEXT:    movge r0, r11
; LINUX-NEXT:    movge r1, r10
; LINUX-NEXT:    lsl r7, r7, #16
; LINUX-NEXT:    movge r2, r9
; LINUX-NEXT:    movge r3, r8
; LINUX-NEXT:    str r7, [sp, #12]
; LINUX-NEXT:    bl __multf3
; LINUX-NEXT:    add sp, sp, #68
; LINUX-NEXT:    pop {r4, r5, r6, r7, r8, r9, r10, r11, pc}
;
; WINDOWS-LABEL: testExpf128:
; WINDOWS-NOT:   ldexp
; WINDOWS:       bl __multf3
; WINDOWS-NOT:   ldexp
; WINDOWS:       .seh_endproc
entry:
  %0 = tail call fp128 @llvm.ldexp.f128.i32(fp128 %val, i32 %a)
  ret fp128 %0
}
