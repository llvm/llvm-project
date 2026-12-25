; NOTE: Do not autogenerate. The NVPTX check generator skips the parameter
; declarations. Check the return value and input pointer widths as well.
; RUN: llc < %s -mtriple=nvptx64-nvidia-cuda -mcpu=sm_50 | FileCheck %s \
; RUN:   --implicit-check-not='{{(ld|st)\.}}'
; RUN: %if ptxas %{ llc < %s -mtriple=nvptx64-nvidia-cuda -mcpu=sm_50 | %ptxas-verify %}

; See PR236020

; Each element occupies 12 bits. The first three elements occupy 36 bits,
; so the fourth element starts halfway through byte 4 and ends in byte 5.
; FIXME: LLVM reads bytes 3 and 4, missing byte 5 entirely.
; CHECK-LABEL: .func (.param .b32 func_retval0) load_v6i12_fourth(
; CHECK-NEXT: .param .b64 load_v6i12_fourth_param_0
; CHECK: ld.param.b64 [[PTR:%rd[0-9]+]], [load_v6i12_fourth_param_0];
; CHECK-NEXT: ld.b8 [[LO:%r[0-9]+]], {{\[}}[[PTR]]+3];
; CHECK-NEXT: ld.b8 [[HI:%r[0-9]+]], {{\[}}[[PTR]]+4];
; CHECK-NEXT: shl.b32 [[SHIFT:%r[0-9]+]], [[HI]], 8;
; CHECK-NEXT: or.b32 [[RESULT:%r[0-9]+]], [[SHIFT]], [[LO]];
; CHECK-NEXT: st.param.b32 [func_retval0], [[RESULT]];
; CHECK-NEXT: ret;
define i32 @load_v6i12_fourth(ptr %src) {
  %v = load <6 x i12>, ptr %src, align 1
  %lane = extractelement <6 x i12> %v, i32 3
  %result = zext i12 %lane to i32
  ret i32 %result
}

; The vector occupies 9 bytes (24 x 3 = 72 bits).
; The last element fits entirely within the final byte (byte 8).
; FIXME: LLVM returns byte 0 without extracting the last value.
; CHECK-LABEL: .func (.param .b32 func_retval0) load_v24i3_last(
; CHECK-NEXT: .param .b64 load_v24i3_last_param_0
; CHECK: ld.param.b64 [[PTR:%rd[0-9]+]], [load_v24i3_last_param_0];
; CHECK-NEXT: ld.b8 [[RESULT:%r[0-9]+]], {{\[}}[[PTR]]];
; CHECK-NEXT: st.param.b32 [func_retval0], [[RESULT]];
; CHECK-NEXT: ret;
define i32 @load_v24i3_last(ptr %src) {
  %v = load <24 x i3>, ptr %src, align 1
  %lane = extractelement <24 x i3> %v, i32 23
  %result = zext i3 %lane to i32
  ret i32 %result
}

; The first 21 elements occupy 63 bits (21 x 3).
; Only one bit remains in byte 7, so the next element needs
; two more bits from byte 8.
; Use align 8 to allow a single 64-bit load of the first eight bytes.
; FIXME: LLVM returns byte 0 instead of combining bits from bytes 7 and 8.
; CHECK-LABEL: .func (.param .b32 func_retval0) load_v24i3_crossing(
; CHECK-NEXT: .param .b64 load_v24i3_crossing_param_0
; CHECK: ld.param.b64 [[PTR:%rd[0-9]+]], [load_v24i3_crossing_param_0];
; CHECK-NEXT: ld.b8 [[RESULT:%r[0-9]+]], {{\[}}[[PTR]]];
; CHECK-NEXT: st.param.b32 [func_retval0], [[RESULT]];
; CHECK-NEXT: ret;
define i32 @load_v24i3_crossing(ptr %src) {
  %v = load <24 x i3>, ptr %src, align 8
  %lane = extractelement <24 x i3> %v, i32 21
  %result = zext i3 %lane to i32
  ret i32 %result
}
