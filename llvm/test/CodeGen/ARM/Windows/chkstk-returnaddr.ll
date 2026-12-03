; RUN: llc -mtriple=thumbv7-windows -verify-machineinstrs %s -o - \
; RUN:   | FileCheck %s --check-prefix=CHECK-DEFAULT-CODE-MODEL
; RUN: llc -mtriple=thumbv7-windows -code-model=large -verify-machineinstrs %s -o - \
; RUN:   | FileCheck %s --check-prefix=CHECK-LARGE-CODE-MODEL

; The call to __chkstk in the prologue clobbers LR, so LR must be preserved
; across it when the return address is read after the prologue.

declare void @use(ptr, ptr)

define void @returnaddr() {
entry:
  %buf = alloca [8192 x i8], align 1
  %ra = call ptr @llvm.returnaddress(i32 0)
  call void @use(ptr %ra, ptr %buf)
  ret void
}

; CHECK-DEFAULT-CODE-MODEL-LABEL: returnaddr:
; CHECK-DEFAULT-CODE-MODEL:            push {r4, r5, r6, lr}
; CHECK-DEFAULT-CODE-MODEL-NEXT:       .seh_save_regs {r4-r6, lr}
; CHECK-DEFAULT-CODE-MODEL-NEXT:       movw r4, #2048
; CHECK-DEFAULT-CODE-MODEL-NEXT:       .seh_nop_w
; CHECK-DEFAULT-CODE-MODEL-NEXT:       bl __chkstk
; CHECK-DEFAULT-CODE-MODEL-NEXT:       .seh_nop_w
; CHECK-DEFAULT-CODE-MODEL-NEXT:       sub.w sp, sp, r4
; CHECK-DEFAULT-CODE-MODEL-NEXT:       .seh_stackalloc_w 8192
; CHECK-DEFAULT-CODE-MODEL-NEXT:       .seh_endprologue
; CHECK-DEFAULT-CODE-MODEL-NEXT:       add.w lr, sp, #8192
; CHECK-DEFAULT-CODE-MODEL-NEXT:       mov r1, sp
; CHECK-DEFAULT-CODE-MODEL-NEXT:       ldr.w r0, [lr, #12]
; CHECK-DEFAULT-CODE-MODEL-NEXT:       bl use

; CHECK-LARGE-CODE-MODEL-LABEL: returnaddr:
; CHECK-LARGE-CODE-MODEL:              push {r4, r5, r6, lr}
; CHECK-LARGE-CODE-MODEL-NEXT:         .seh_save_regs {r4-r6, lr}
; CHECK-LARGE-CODE-MODEL-NEXT:         movw r4, #2048
; CHECK-LARGE-CODE-MODEL-NEXT:         .seh_nop_w
; CHECK-LARGE-CODE-MODEL-NEXT:         movw r12, :lower16:__chkstk
; CHECK-LARGE-CODE-MODEL-NEXT:         movt r12, :upper16:__chkstk
; CHECK-LARGE-CODE-MODEL-NEXT:         .seh_nop_w
; CHECK-LARGE-CODE-MODEL-NEXT:         .seh_nop_w
; CHECK-LARGE-CODE-MODEL-NEXT:         blx r12
; CHECK-LARGE-CODE-MODEL-NEXT:         .seh_nop
; CHECK-LARGE-CODE-MODEL-NEXT:         sub.w sp, sp, r4
; CHECK-LARGE-CODE-MODEL-NEXT:         .seh_stackalloc_w 8192
; CHECK-LARGE-CODE-MODEL-NEXT:         .seh_endprologue
; CHECK-LARGE-CODE-MODEL-NEXT:         add.w lr, sp, #8192
; CHECK-LARGE-CODE-MODEL-NEXT:         mov r1, sp
; CHECK-LARGE-CODE-MODEL-NEXT:         ldr.w r0, [lr, #12]
; CHECK-LARGE-CODE-MODEL-NEXT:         bl use
