; Check that asynchronous CFI directives are correctly emitted for
; functions that have a homogeneous prologue and epilogue as well as
; PACRET / PAuth_LR (Return address signing methods).

; RUN: llc --mtriple="aarch64" --homogeneous-prolog-epilog \
; RUN:   --enable-machine-outliner=never -aarch64-cfi-llvm-set-ra-sign-state=never \
; RUN:   -aarch64-enable-async-unwind-for-minsize \
; RUN:   %s -o - | FileCheck %s --check-prefixes=CHECK,NEGATE

; RUN: llc --mtriple="aarch64" --homogeneous-prolog-epilog \
; RUN:   --enable-machine-outliner=never -aarch64-cfi-llvm-set-ra-sign-state=always \
; RUN:   -aarch64-enable-async-unwind-for-minsize \
; RUN:   %s -o - | FileCheck %s --check-prefixes=CHECK,SET

; CHECK-LABEL: bar_a_key:
; CHECK-NEXT:  .cfi_startproc
; CHECK:       hint #25
; NEGATE-NEXT: .cfi_negate_ra_state{{$}}
; SET-NEXT:    .cfi_set_ra_state 1, 0
; CHECK-NEXT:  stp x29, x30, [sp, #-48]!
; CHECK:       bl OUTLINED_FUNCTION_PROLOG_FRAME0_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK:       bl OUTLINED_FUNCTION_EPILOG_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK-NEXT:  .cfi_def_cfa wsp, 0
; CHECK:       .cfi_same_value w30
; CHECK:       nop
; CHECK:       hint #29
; NEGATE-NEXT: .cfi_negate_ra_state{{$}}
; SET-NEXT:    .cfi_set_ra_state 0, 0
; CHECK-NEXT:  ret{{$}}
; CHECK:       .cfi_endproc

; CHECK-LABEL: bar_b_key:
; CHECK-NEXT:  .cfi_startproc
; CHECK:       .cfi_b_key_frame
; CHECK-NEXT:  pacibsp
; NEGATE-NEXT: .cfi_negate_ra_state{{$}}
; SET-NEXT:    .cfi_set_ra_state 1, 0
; CHECK-NEXT:  stp x29, x30, [sp, #-48]!
; CHECK:       bl OUTLINED_FUNCTION_PROLOG_FRAME0_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK:       bl OUTLINED_FUNCTION_EPILOG_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK-NEXT:  .cfi_def_cfa wsp, 0
; CHECK:       .cfi_same_value w30
; CHECK:       nop
; CHECK:       retab
; CHECK:       .cfi_endproc

; CHECK-LABEL: bar_pauth_lr:
; CHECK-NEXT:  .cfi_startproc
; CHECK:       .cfi_non_hint_pauth_frame
; NEGATE-NEXT: .cfi_negate_ra_state_with_pc
; CHECK-NEXT:  [[PAC:[.]Ltmp[0-9]+]]:
; CHECK-NEXT:  paciasppc
; SET-NEXT:    .cfi_set_ra_state 2, [[PAC]]{{$}}
; CHECK-NEXT:  stp x29, x30, [sp, #-48]!
; CHECK:       bl OUTLINED_FUNCTION_PROLOG_FRAME0_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK:       bl OUTLINED_FUNCTION_EPILOG_x19x20x21x22x30x29__ASYNC_UW_INFO
; CHECK-NEXT:  .cfi_def_cfa wsp, 0
; CHECK:       .cfi_same_value w30
; CHECK:       nop
; CHECK:       retaasppc [[PAC]]{{$}}
; CHECK:       .cfi_endproc

; CHECK-LABEL: OUTLINED_FUNCTION_PROLOG_FRAME0_x19x20x21x22x30x29__ASYNC_UW_INFO:
; CHECK-NEXT:  .cfi_startproc
; CHECK-NOT:   [[PAC]]
; CHECK:       ret{{$}}
; CHECK:       .cfi_endproc

; CHECK-LABEL: OUTLINED_FUNCTION_EPILOG_x19x20x21x22x30x29__ASYNC_UW_INFO:
; CHECK-NEXT:  .cfi_startproc
; CHECK-NEXT:  .cfi_return_column w16
; CHECK-NOT:   [[PAC]]
; CHECK:       ret x16
; CHECK:       .cfi_endproc

declare void @foo()

define void @bar_a_key() #0 {
    call void asm sideeffect "", "~{x19},~{x20},~{x21},~{x22}"()
    call void @foo()
    ret void
}

define void @bar_b_key() #1 {
    call void asm sideeffect "", "~{x19},~{x20},~{x21},~{x22}"()
    call void @foo()
    ret void
}

define void @bar_pauth_lr() #2 {
    call void asm sideeffect "", "~{x19},~{x20},~{x21},~{x22}"()
    call void @foo()
    ret void
}

attributes #0 = { minsize uwtable "frame-pointer"="all" "sign-return-address"="all" "sign-return-address-key"="a_key" "target-features"="-pauth"}
attributes #1 = { minsize uwtable "frame-pointer"="all" "sign-return-address"="all" "sign-return-address-key"="b_key" "target-features"="+pauth"}
attributes #2 = { minsize uwtable "frame-pointer"="all" "sign-return-address"="all" "sign-return-address-key"="a_key" "target-features"="+pauth,+pauth-lr" "branch-protection-pauth-lr"}
