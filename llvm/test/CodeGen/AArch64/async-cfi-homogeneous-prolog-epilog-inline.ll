; Check that asynchronous CFI directives are correctly being emitted for functions
; that have inline homogeneous prologues and epilogues.

; RUN: llc --mtriple="aarch64" --homogeneous-prolog-epilog --enable-machine-outliner=never \
; RUN:   -aarch64-enable-async-unwind-for-minsize -frame-helper-size-threshold=100 \
; RUN:   %s -o - | FileCheck %s --implicit-check-not=OUTLINED_FUNCTION_

; CHECK-LABEL: bar:
; CHECK:       .cfi_startproc
; CHECK: stp x29, x30, [sp, #-48]!
; CHECK-NEXT: .cfi_def_cfa_offset 48
; CHECK-NEXT: .cfi_offset w29, -48
; CHECK-NEXT: .cfi_offset w30, -40

; CHECK-NEXT: stp x22, x21, [sp, #16]
; CHECK-NEXT: .cfi_offset w22, -32
; CHECK-NEXT: .cfi_offset w21, -24

; CHECK-NEXT: stp x20, x19, [sp, #32]
; CHECK-NEXT: .cfi_offset w20, -16
; CHECK-NEXT: .cfi_offset w19, -8

; CHECK-NEXT: mov x29, sp
; CHECK-NEXT: .cfi_def_cfa w29, 48

; CHECK: sub sp, sp, #16
; CHECK: add sp, sp, #16
; CHECK-NEXT: .cfi_def_cfa wsp, 48
; CHECK-NEXT: ldp x20, x19, [sp, #32]
; CHECK-NEXT: .cfi_same_value w19
; CHECK-NEXT: .cfi_same_value w20

; CHECK-NEXT: ldp x22, x21, [sp, #16]
; CHECK-NEXT: .cfi_same_value w21
; CHECK-NEXT: .cfi_same_value w22

; CHECK-NEXT: ldp x29, x30, [sp], #48
; CHECK-NEXT: .cfi_def_cfa wsp, 0
; CHECK-NEXT: .cfi_same_value w30
; CHECK-NEXT: .cfi_same_value w29
; CHECK: ret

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

declare void @foo(i32 noundef) #1

attributes #0 = { minsize noinline nounwind uwtable "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+fp-armv8,+neon,+v8a,-fmv" }
attributes #1 = { "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="generic" "target-features"="+fp-armv8,+neon,+v8a,-fmv" }
attributes #2 = { nounwind }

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