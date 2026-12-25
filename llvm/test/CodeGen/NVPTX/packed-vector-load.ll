; NOTE: Do not autogenerate. The NVPTX check generator skips the parameter
; declarations. Check the return value and input pointer widths as well.
; See https://github.com/llvm/llvm-project/issues/236020
; RUN: llc < %s -mtriple=nvptx64-nvidia-cuda -mcpu=sm_50 -verify-machineinstrs | FileCheck %s \
; RUN:   --implicit-check-not='{{(ld|st)\.}}'
; RUN: %if ptxas %{ llc < %s -mtriple=nvptx64-nvidia-cuda -mcpu=sm_50 -verify-machineinstrs | %ptxas-verify %}

; Each 12-bit value in <6 x i12> takes up one and a half bytes.
; The first three values fill bytes 0 through 3 and half of byte 4.
; The fourth value (index 3) uses the other half of byte 4 and all of byte 5.
; CHECK-LABEL: .func (.param .b32 func_retval0) load_v6i12_fourth(
; CHECK-NEXT: .param .b64 load_v6i12_fourth_param_0
; CHECK: ld.param.b64 [[PTR:%rd[0-9]+]], [load_v6i12_fourth_param_0];
; CHECK-NEXT: ld.b8 [[LO:%rd[0-9]+]], {{\[}}[[PTR]]+4];
; CHECK-NEXT: ld.b8 [[HI:%rd[0-9]+]], {{\[}}[[PTR]]+5];
; CHECK-NEXT: shl.b64 [[SHIFT:%rd[0-9]+]], [[HI]], 8;
; CHECK-NEXT: or.b64 [[WORD:%rd[0-9]+]], [[SHIFT]], [[LO]];
; CHECK-NEXT: shr.u64 [[RESULT:%rd[0-9]+]], [[WORD]], 4;
; CHECK-NEXT: st.param.b32 [func_retval0], [[RESULT]];
; CHECK-NEXT: ret;
define i32 @load_v6i12_fourth(ptr %src) {
  %v = load <6 x i12>, ptr %src, align 1
  %lane = extractelement <6 x i12> %v, i32 3
  %result = zext i12 %lane to i32
  ret i32 %result
}

; <24 x i3> packs 24 three-bit values into nine bytes.
; The last value (index 23) fits entirely in the last byte (byte 8).
; Skip the lower 5 bits of that byte and keep the top 3.
; CHECK-LABEL: .func (.param .b32 func_retval0) load_v24i3_last(
; CHECK-NEXT: .param .b64 load_v24i3_last_param_0
; CHECK: ld.param.b64 [[PTR:%rd[0-9]+]], [load_v24i3_last_param_0];
; CHECK-NEXT: ld.b8 [[BYTE:%rd[0-9]+]], {{\[}}[[PTR]]+8];
; CHECK-NEXT: shr.u64 [[RESULT:%rd[0-9]+]], [[BYTE]], 5;
; CHECK-NEXT: st.param.b32 [func_retval0], [[RESULT]];
; CHECK-NEXT: ret;
define i32 @load_v24i3_last(ptr %src) {
  %v = load <24 x i3>, ptr %src, align 1
  %lane = extractelement <24 x i3> %v, i32 23
  %result = zext i3 %lane to i32
  ret i32 %result
}

; <24 x i3> packs 24 three-bit values into nine bytes.
; The first 21 values use 63 bits. The next value (index 21) crosses
; the 64-bit boundary. It uses the top bit of byte 7 and the bottom
; 2 bits of byte 8.
; Use align 8 so LLVM can read the first eight bytes in one 64-bit load.
; CHECK-LABEL: .func (.param .b32 func_retval0) load_v24i3_crossing(
; CHECK-NEXT: .param .b64 load_v24i3_crossing_param_0
; CHECK: ld.param.b64 [[PTR:%rd[0-9]+]], [load_v24i3_crossing_param_0];
; CHECK-NEXT: ld.b8 [[TAIL:%rd[0-9]+]], {{\[}}[[PTR]]+8];
; CHECK-NEXT: mov.b64 {[[TAIL_LO:%r[0-9]+]], [[TAIL_HI:%r[0-9]+]]}, [[TAIL]];
; CHECK-NEXT: ld.b64 [[HEAD:%rd[0-9]+]], {{\[}}[[PTR]]];
; CHECK-NEXT: mov.b64 {[[HEAD_LO:%r[0-9]+]], [[HEAD_HI:%r[0-9]+]]}, [[HEAD]];
; CHECK-NEXT: shf.l.wrap.b32 [[LO:%r[0-9]+]], [[HEAD_HI]], [[TAIL_LO]], 1;
; CHECK-NEXT: shf.l.wrap.b32 [[HI:%r[0-9]+]], [[TAIL_LO]], [[TAIL_HI]], 1;
; CHECK-NEXT: mov.b64 [[JOIN:%rd[0-9]+]], {[[LO]], [[HI]]};
; CHECK-NEXT: cvt.u32.u64 [[BITS:%r[0-9]+]], [[JOIN]];
; CHECK-NEXT: and.b32 [[RESULT:%r[0-9]+]], [[BITS]], 7;
; CHECK-NEXT: st.param.b32 [func_retval0], [[RESULT]];
; CHECK-NEXT: ret;
define i32 @load_v24i3_crossing(ptr %src) {
  %v = load <24 x i3>, ptr %src, align 8
  %lane = extractelement <24 x i3> %v, i32 21
  %result = zext i3 %lane to i32
  ret i32 %result
}
