; RUN: llc -mtriple=thumbv5e-none-eabi -mcpu=arm926ej-s -o - --verify-machineinstrs %s | FileCheck %s --check-prefix=CHECK-V5
; RUN: llc -mtriple=thumbv6m-none-eabi -o - --verify-machineinstrs %s | FileCheck %s --check-prefix=CHECK-V6M

%struct.data = type { [16 x i8] }

declare void @use(ptr, ptr)

define void @test_tADDframe_base_ptr(i32 %n) {
; CHECK-V5-LABEL: test_tADDframe_base_ptr:
; CHECK-V5:         mov r6, sp
; CHECK-V5-NOT:     mov r0, r6
; CHECK-V5:         adds r0, r6, #0
; CHECK-V5:         bl use
;
; CHECK-V6M-LABEL: test_tADDframe_base_ptr:
; CHECK-V6M:         mov r6, sp
; CHECK-V6M:         mov r0, r6
; CHECK-V6M:         bl use
entry:
  %fixed = alloca %struct.data, align 8
  %vla = alloca i8, i32 %n, align 8
  call void @use(ptr %fixed, ptr %vla)
  ret void
}
