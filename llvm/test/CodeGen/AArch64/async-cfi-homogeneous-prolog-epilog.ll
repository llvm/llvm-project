; Check that asynchronous CFI directives are correctly emitted for
; functions that have a homogeneous prologue and epilogue.

; RUN: llc --mtriple="aarch64" --homogeneous-prolog-epilog --enable-machine-outliner=never \
; RUN:   -aarch64-enable-async-unwind-for-minsize %s -o - | FileCheck %s

; CHECK-LABEL: bar:
; CHECK:      .cfi_startproc
; CHECK:      stp     x29, x30, [sp, #-48]!
; CHECK-NEXT: .cfi_def_cfa_offset 48
; CHECK-NEXT: .cfi_offset w29, -48
; CHECK-NEXT: .cfi_offset w30, -40

; CHECK:      bl      OUTLINED_FUNCTION_PROLOG_FRAME0_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK-NEXT: .cfi_def_cfa w29, 48
; CHECK-NEXT: .cfi_offset w19, -8
; CHECK-NEXT: .cfi_offset w20, -16
; CHECK-NEXT: .cfi_offset w21, -24
; CHECK-NEXT: .cfi_offset w22, -32
; CHECK-NEXT: .cfi_offset w30, -40
; CHECK-NEXT: .cfi_offset w29, -48

; CHECK:      sub     sp, sp, #16
; CHECK-NEXT: stur    w0, [x29, #-4]

; CHECK:      add     sp, sp, #16
; CHECK-NEXT: bl      OUTLINED_FUNCTION_EPILOG_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK-NEXT: .cfi_def_cfa wsp, 0
; CHECK-NEXT: .cfi_same_value w19
; CHECK-NEXT: .cfi_same_value w20
; CHECK-NEXT: .cfi_same_value w21
; CHECK-NEXT: .cfi_same_value w22
; CHECK-NEXT: .cfi_same_value w30
; CHECK-NEXT: .cfi_same_value w29
; CHECK-NEXT: nop
; CHECK-NEXT: .cfi_restore w19
; CHECK-NEXT: .cfi_restore w20
; CHECK-NEXT: .cfi_restore w21
; CHECK-NEXT: .cfi_restore w22
; CHECK-NEXT: .cfi_restore w30
; CHECK-NEXT: .cfi_restore w29
; CHECK-NEXT: ret
; CHECK:      .cfi_endproc



; CHECK-LABEL: bar_no_fp:
; CHECK:      .cfi_startproc
; CHECK:      stp x29, x30, [sp, #-48]!
; CHECK-NEXT: .cfi_def_cfa_offset 48
; CHECK-NEXT: .cfi_offset w29, -48
; CHECK-NEXT: .cfi_offset w30, -40

; CHECK-NEXT: bl OUTLINED_FUNCTION_PROLOG_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK-NEXT: .cfi_offset w19, -8
; CHECK-NEXT: .cfi_offset w20, -16
; CHECK-NEXT: .cfi_offset w21, -24
; CHECK-NEXT: .cfi_offset w22, -32
; CHECK-NEXT: .cfi_offset w30, -40
; CHECK-NEXT: .cfi_offset w29, -48

; CHECK-NEXT: sub sp, sp, #16
; CHECK-NEXT: .cfi_def_cfa_offset 64
; CHECK-NEXT: stp w1, w0, [sp, #8]
; CHECK-NEXT: mov     w0, w0

; CHECK: bl foo
; CHECK: add sp, sp, #16
; CHECK-NEXT: .cfi_def_cfa_offset 48

; CHECK-NEXT: bl OUTLINED_FUNCTION_EPILOG_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK-NEXT: .cfi_def_cfa wsp, 0
; CHECK-NEXT: .cfi_same_value w19
; CHECK-NEXT: .cfi_same_value w20
; CHECK-NEXT: .cfi_same_value w21
; CHECK-NEXT: .cfi_same_value w22
; CHECK-NEXT: .cfi_same_value w30
; CHECK-NEXT: .cfi_same_value w29
; CHECK-NEXT: nop
; CHECK-NEXT: .cfi_restore w19
; CHECK-NEXT: .cfi_restore w20
; CHECK-NEXT: .cfi_restore w21
; CHECK-NEXT: .cfi_restore w22
; CHECK-NEXT: .cfi_restore w30
; CHECK-NEXT: .cfi_restore w29

; CHECK-NEXT: ret
; CHECK: .cfi_endproc

; The caller and helper each allocate half of the 64-byte save area.
; CHECK-LABEL: bar_mixed:
; CHECK:      .cfi_startproc
; CHECK:      stp x29, x30, [sp, #-32]!
; CHECK-NEXT: .cfi_def_cfa_offset 32
; CHECK-NEXT: .cfi_offset w29, -32
; CHECK-NEXT: .cfi_offset w30, -24
; CHECK-NEXT: bl OUTLINED_FUNCTION_PROLOG_FRAME32_x19x20x30x29d8d9d10d11__ASYNC_UW_INFO
; CHECK-NEXT: .cfi_def_cfa w29, 32
; CHECK-NEXT: .cfi_offset w19, -8
; CHECK-NEXT: .cfi_offset w20, -16
; CHECK-NEXT: .cfi_offset w30, -24
; CHECK-NEXT: .cfi_offset w29, -32
; CHECK-NEXT: .cfi_offset b8, -40
; CHECK-NEXT: .cfi_offset b9, -48
; CHECK-NEXT: .cfi_offset b10, -56
; CHECK-NEXT: .cfi_offset b11, -64

; CHECK:      sub sp, sp, #16
; CHECK-NOT:  .cfi_def_cfa
; CHECK:      add sp, sp, #16
; CHECK-NEXT: bl OUTLINED_FUNCTION_EPILOG_x19x20x30x29d8d9d10d11__ASYNC_UW_INFO
; CHECK-NEXT: .cfi_def_cfa wsp, 0
; CHECK-NEXT: .cfi_same_value w19
; CHECK-NEXT: .cfi_same_value w20
; CHECK-NEXT: .cfi_same_value w30
; CHECK-NEXT: .cfi_same_value w29
; CHECK-NEXT: .cfi_same_value b8
; CHECK-NEXT: .cfi_same_value b9
; CHECK-NEXT: .cfi_same_value b10
; CHECK-NEXT: .cfi_same_value b11
; CHECK-NEXT: nop
; CHECK:      ret
; CHECK:      .cfi_endproc

; bar and bar_no_fp share the same epilogue helper.

; CHECK-LABEL: OUTLINED_FUNCTION_PROLOG_FRAME0_x19x20x21x22x30x29__ASYNC_UW_INFO:
; CHECK-NEXT:      .cfi_startproc

; CHECK:      stp     x22, x21, [sp, #16]
; CHECK-NEXT: .cfi_offset w22, 16
; CHECK-NEXT: .cfi_offset w21, 24

; CHECK-NEXT: stp     x20, x19, [sp, #32]
; CHECK-NEXT: .cfi_offset w20, 32
; CHECK-NEXT: .cfi_offset w19, 40
; CHECK-NEXT: mov     x29, sp
; CHECK-NEXT: .cfi_offset w29, 0

; CHECK-NEXT: ret
; CHECK:      .cfi_endproc

; CHECK-LABEL: OUTLINED_FUNCTION_EPILOG_x19x20x21x22x30x29__ASYNC_UW_INFO:
; CHECK-NEXT: .cfi_startproc
; CHECK-NEXT: .cfi_return_column w16

; CHECK:      .cfi_def_cfa wsp, 48
; CHECK-NEXT: .cfi_offset w20, -16
; CHECK-NEXT: .cfi_offset w19, -8
; CHECK-NEXT: .cfi_offset w22, -32
; CHECK-NEXT: .cfi_offset w21, -24
; CHECK-NEXT: .cfi_offset w29, -48
; CHECK-NEXT: .cfi_offset w30, -40

; CHECK-NEXT: .cfi_escape 0x16, 0x10, 0x02, 0x8e, 0x04
; CHECK-NEXT: mov     x16, x30
; CHECK-NEXT: .cfi_escape 0x16, 0x10, 0x02, 0x80, 0x04

; CHECK-NEXT: ldp     x20, x19, [sp, #32]
; CHECK-NEXT: .cfi_same_value w19
; CHECK-NEXT: .cfi_same_value w20

; CHECK-NEXT: ldp     x22, x21, [sp, #16]
; CHECK-NEXT: .cfi_same_value w21
; CHECK-NEXT: .cfi_same_value w22

; CHECK-NEXT: ldp     x29, x30, [sp], #48
; CHECK-NEXT: .cfi_def_cfa wsp, 0
; CHECK-NEXT: .cfi_same_value w30
; CHECK-NEXT: .cfi_same_value w29

; CHECK-NEXT: ret     x16
; CHECK:      .cfi_endproc


; CHECK-LABEL: OUTLINED_FUNCTION_PROLOG_x19x20x21x22x30x29__ASYNC_UW_INFO:
; CHECK-NEXT: .cfi_startproc

; CHECK: stp x22, x21, [sp, #16]
; CHECK-NEXT: .cfi_offset w22, 16
; CHECK-NEXT: .cfi_offset w21, 24
; CHECK-NEXT: stp x20, x19, [sp, #32]
; CHECK-NEXT: .cfi_offset w20, 32
; CHECK-NEXT: .cfi_offset w19, 40
; CHECK-NEXT: ret
; CHECK: .cfi_endproc


; The prologue helper's CFA is the caller's SP after the FP/LR spill.
; CHECK-LABEL: OUTLINED_FUNCTION_PROLOG_FRAME32_x19x20x30x29d8d9d10d11__ASYNC_UW_INFO:
; CHECK-NEXT: .cfi_startproc
; CHECK:      stp d11, d10, [sp, #-32]!
; CHECK-NEXT: .cfi_def_cfa_offset 32
; CHECK-NEXT: .cfi_offset b11, -32
; CHECK-NEXT: .cfi_offset b10, -24
; CHECK-NEXT: stp d9, d8, [sp, #16]
; CHECK-NEXT: .cfi_offset b9, -16
; CHECK-NEXT: .cfi_offset b8, -8
; CHECK-NEXT: stp x20, x19, [sp, #48]
; CHECK-NEXT: .cfi_offset w20, 16
; CHECK-NEXT: .cfi_offset w19, 24
; CHECK-NEXT: add x29, sp, #32
; CHECK-NEXT: .cfi_offset w29, 0
; CHECK-NEXT: ret
; CHECK:      .cfi_endproc

; FP and LR are restored before the floating-point registers.
; CHECK-LABEL: OUTLINED_FUNCTION_EPILOG_x19x20x30x29d8d9d10d11__ASYNC_UW_INFO:
; CHECK-NEXT: .cfi_startproc
; CHECK-NEXT: .cfi_return_column w16
; CHECK:      .cfi_def_cfa wsp, 64
; CHECK-NEXT: .cfi_offset w20, -16
; CHECK-NEXT: .cfi_offset w19, -8
; CHECK-NEXT: .cfi_offset w29, -32
; CHECK-NEXT: .cfi_offset w30, -24
; CHECK-NEXT: .cfi_offset b9, -48
; CHECK-NEXT: .cfi_offset b8, -40
; CHECK-NEXT: .cfi_offset b11, -64
; CHECK-NEXT: .cfi_offset b10, -56

; CHECK-NEXT: .cfi_escape 0x16, 0x10, 0x02, 0x8e, 0x04
; CHECK-NEXT: mov x16, x30
; CHECK-NEXT: .cfi_escape 0x16, 0x10, 0x02, 0x80, 0x04

; CHECK-NEXT: ldp x20, x19, [sp, #48]
; CHECK-NEXT: .cfi_same_value w19
; CHECK-NEXT: .cfi_same_value w20
; CHECK-NEXT: ldp x29, x30, [sp, #32]
; CHECK-NEXT: .cfi_same_value w30
; CHECK-NEXT: .cfi_same_value w29
; CHECK-NEXT: ldp d9, d8, [sp, #16]
; CHECK-NEXT: .cfi_same_value b8
; CHECK-NEXT: .cfi_same_value b9
; CHECK-NEXT: ldp d11, d10, [sp], #64
; CHECK-NEXT: .cfi_def_cfa wsp, 0
; CHECK-NEXT: .cfi_same_value b10
; CHECK-NEXT: .cfi_same_value b11
; CHECK-NEXT: ret x16
; CHECK:      .cfi_endproc

; Function Attrs: minsize noinline nounwind uwtable
define dso_local i32 @bar(i32 noundef %a, i32 noundef %b) #0 {
entry:
  %a.addr = alloca i32, align 4
  %b.addr = alloca i32, align 4
  store i32 %a, ptr %a.addr, align 4
  store i32 %b, ptr %b.addr, align 4
  call void asm sideeffect "", "~{x19},~{x20},~{x21},~{x22}"() #2, !srcloc !11
  %0 = load i32, ptr %a.addr, align 4
  call void @foo(i32 noundef %0)
  %1 = load i32, ptr %a.addr, align 4
  %2 = load i32, ptr %b.addr, align 4
  %add = add nsw i32 %1, %2
  ret i32 %add
}

; Function Attrs: minsize noinline nounwind uwtable
define dso_local i32 @bar_no_fp(i32 noundef %a, i32 noundef %b) #3 {
entry:
  %a.addr = alloca i32, align 4
  %b.addr = alloca i32, align 4
  store i32 %a, ptr %a.addr, align 4
  store i32 %b, ptr %b.addr, align 4
  call void asm sideeffect "", "~{x19},~{x20},~{x21},~{x22}"() #2, !srcloc !11
  %0 = load i32, ptr %a.addr, align 4
  call void @foo(i32 noundef %0)
  %1 = load i32, ptr %a.addr, align 4
  %2 = load i32, ptr %b.addr, align 4
  %add = add nsw i32 %1, %2
  ret i32 %add
}


define dso_local i32 @bar_mixed(i32 noundef %a, i32 noundef %b) #0 {
entry:
  %a.addr = alloca i32, align 4
  %b.addr = alloca i32, align 4
  store i32 %a, ptr %a.addr, align 4
  store i32 %b, ptr %b.addr, align 4
  call void asm sideeffect "", "~{x19},~{x20},~{d8},~{d9},~{d10},~{d11}"() #2, !srcloc !11
  %0 = load i32, ptr %a.addr, align 4
  call void @foo(i32 noundef %0)
  %1 = load i32, ptr %a.addr, align 4
  %2 = load i32, ptr %b.addr, align 4
  %add = add nsw i32 %1, %2
  ret i32 %add
}

declare void @foo(i32 noundef) #1

attributes #0 = { minsize noinline nounwind uwtable "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+fp-armv8,+neon,+v8a,-fmv" }
attributes #1 = { "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+fp-armv8,+neon,+v8a,-fmv" }
attributes #2 = { nounwind }
attributes #3 = { minsize noinline nounwind uwtable "frame-pointer"="none" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+fp-armv8,+neon,+v8a,-fmv" }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8, !9, !10}

!0 = !{i32 2, !"debugger-tuning", !"gdb"}
!1 = !{i32 1, !"ptrauth-elf-got", i32 0}
!2 = !{i32 1, !"ptrauth-init-fini", i32 0}
!3 = !{i32 1, !"ptrauth-init-fini-address-discrimination", i32 0}
!4 = !{i32 1, !"ptrauth-sign-personality", i32 0}
!5 = !{i32 1, !"aarch64-elf-pauthabi-platform", i32 268435458}
!6 = !{i32 1, !"aarch64-elf-pauthabi-version", i32 0}
!7 = !{i32 8, !"PIC Level", i32 2}
!8 = !{i32 7, !"PIE Level", i32 2}
!9 = !{i32 7, !"uwtable", i32 2}
!10 = !{i32 7, !"frame-pointer", i32 4}
!11 = !{i64 102}
