; NOTE: Do not autogenerate. Check parameter sizes as well as the loads and stores.
; See https://github.com/llvm/llvm-project/issues/246551
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_50 -O0 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O0
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_50 -O3 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O3
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_50 -O0 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O0
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_50 -O3 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O3
; RUN: %if ptxas %{ llc < %s -mtriple=nvptx64 -mcpu=sm_50 -O0 -verify-machineinstrs | %ptxas-verify %}

; Check the sizes of the arguments and return values declared by the callees.
; CHECK-DAG: .extern .func (.param .align 1 .b8 func_retval0[1]) callee_v2i4
; CHECK-DAG: .param .align 1 .b8 callee_v2i4_param_0[1]
; CHECK-DAG: .extern .func (.param .align 2 .b8 func_retval0[2]) callee_v4i4
; CHECK-DAG: .param .align 2 .b8 callee_v4i4_param_0[2]
; CHECK-DAG: .extern .func (.param .align 4 .b8 func_retval0[8]) callee_pair
; CHECK-DAG: .param .align 4 .b8 callee_pair_param_0[8]
; CHECK-DAG: .param .align 4 .b8 take_padded_v4i3_pair_param_0[8]
; CHECK-DAG: .param .align 4 .b8 take_byval_v4i3_pair_param_0[4]
; CHECK-DAG: .param .align 4 .b8 take_byval_v4i4_pair_param_0[4]

; Read a pair of four-bit lanes as an i8.
; FIXME: NVPTX also reads bytes 2 and 3 of a one-byte parameter.
; CHECK-LABEL: .entry v2i4_param(
; CHECK: .param .align 1 .b8 v2i4_param_param_0[1]
; CHECK-DAG: ld.param.b8 {{%r[0-9]+}}, [v2i4_param_param_0];
; CHECK-DAG: ld.param.b8 {{%r[0-9]+}}, [v2i4_param_param_0+2];
; CHECK-DAG: ld.param.b8 {{%r[0-9]+}}, [v2i4_param_param_0+3];
; CHECK: st.global.b8
; CHECK: ret;
define ptx_kernel void @v2i4_param(<2 x i4> %v, ptr addrspace(1) %out) {
  %b = bitcast <2 x i4> %v to i8
  store i8 %b, ptr addrspace(1) %out, align 1
  ret void
}

; Read lane 3 from bits 12-15 of the two-byte parameter.
; FIXME: The load starts at byte 2, past the end of the parameter.
; CHECK-LABEL: .entry v4i4_param(
; CHECK: .param .align 2 .b8 v4i4_param_param_0[2]
; CHECK: ld.param.b16 {{%r[0-9]+}}, [v4i4_param_param_0+2];
; CHECK: and.b32 {{.*}}, 15;
; CHECK: st.global.b32
; CHECK: ret;
define ptx_kernel void @v4i4_param(<4 x i4> %v, ptr addrspace(1) %out) {
  %e = extractelement <4 x i4> %v, i32 3
  %z = zext i4 %e to i32
  store i32 %z, ptr addrspace(1) %out, align 4
  ret void
}

; Read lane 3 from bits 9-11, just below the four padding bits.
; FIXME: The load starts at byte 2, past the end of the parameter.
; CHECK-LABEL: .entry v4i3_param(
; CHECK: .param .align 2 .b8 v4i3_param_param_0[2]
; CHECK: ld.param.b16 {{%r[0-9]+}}, [v4i3_param_param_0+2];
; CHECK: and.b32 {{.*}}, 7;
; CHECK: st.global.b32
; CHECK: ret;
define ptx_kernel void @v4i3_param(<4 x i3> %v, ptr addrspace(1) %out) {
  %e = extractelement <4 x i3> %v, i32 3
  %z = zext i3 %e to i32
  store i32 %z, ptr addrspace(1) %out, align 4
  ret void
}

declare <2 x i4> @callee_v2i4(<2 x i4>)

; Pass two four-bit lanes to a device function and return its result.
; FIXME: The argument and result each take one byte, but NVPTX copies four.
; CHECK-LABEL: .func (.param .align 1 .b8 func_retval0[1]) roundtrip_v2i4(
; CHECK: .param .align 1 .b8 roundtrip_v2i4_param_0[1]
; CHECK-DAG: ld.param.b8 [[A0:%r[0-9]+]], [roundtrip_v2i4_param_0];
; CHECK-DAG: ld.param.b8 [[A1:%r[0-9]+]], [roundtrip_v2i4_param_0+1];
; CHECK-DAG: ld.param.b8 [[A2:%r[0-9]+]], [roundtrip_v2i4_param_0+2];
; CHECK-DAG: ld.param.b8 [[A3:%r[0-9]+]], [roundtrip_v2i4_param_0+3];
; CHECK: .param .align 1 .b8 param0[1];
; CHECK: .param .align 1 .b8 retval0[1];
; CHECK-DAG: st.param.b8 [param0], [[A0]];
; CHECK-DAG: st.param.b8 [param0+1], [[A1]];
; CHECK-DAG: st.param.b8 [param0+2], [[A2]];
; CHECK-DAG: st.param.b8 [param0+3], [[A3]];
; CHECK: call.uni (retval0), callee_v2i4, (param0);
; CHECK-DAG: ld.param.b8 [[R0:%r[0-9]+]], [retval0];
; CHECK-DAG: ld.param.b8 {{%r[0-9]+}}, [retval0+1];
; CHECK-DAG: ld.param.b8 {{%r[0-9]+}}, [retval0+2];
; CHECK-DAG: ld.param.b8 {{%r[0-9]+}}, [retval0+3];
; CHECK-DAG: st.param.b8 [func_retval0], [[R0]];
; CHECK-DAG: st.param.b8 [func_retval0+1], {{%r[0-9]+}};
; CHECK-DAG: st.param.b8 [func_retval0+2], {{%r[0-9]+}};
; CHECK-DAG: st.param.b8 [func_retval0+3], {{%r[0-9]+}};
; CHECK: ret;
define <2 x i4> @roundtrip_v2i4(<2 x i4> %v) {
  %r = call <2 x i4> @callee_v2i4(<2 x i4> %v)
  ret <2 x i4> %r
}

declare <4 x i4> @callee_v4i4(<4 x i4>)

; Bitcast the argument and the returned vector to i16 and store both results.
; FIXME: NVPTX copies four bytes for each two-byte argument and return value.
; CHECK-LABEL: .entry returned_bits_v4i4(
; CHECK: .param .align 2 .b8 returned_bits_v4i4_param_0[2]
; CHECK-DAG: ld.param.b16 [[ARG_LO:%r[0-9]+]], [returned_bits_v4i4_param_0];
; CHECK-DAG: ld.param.b16 [[ARG_HI:%r[0-9]+]], [returned_bits_v4i4_param_0+2];
; CHECK: .param .align 2 .b8 param0[2];
; CHECK: .param .align 2 .b8 retval0[2];
; CHECK-DAG: st.param.b16 [param0], [[ARG_LO]];
; CHECK-DAG: st.param.b16 [param0+2], [[ARG_HI]];
; CHECK: call.uni (retval0), callee_v4i4, (param0);
; CHECK-DAG: ld.param.b16 {{%r[0-9]+}}, [retval0];
; CHECK-DAG: ld.param.b16 {{%r[0-9]+}}, [retval0+2];
; CHECK: st.global.b64 {{\[}}[[OUT:%rd?[0-9]+]]], {{%rd[0-9]+}};
; CHECK: st.global.b64 {{\[}}[[OUT]]+8], {{%rd[0-9]+}};
; CHECK: ret;
define ptx_kernel void @returned_bits_v4i4(<4 x i4> %v, ptr addrspace(1) %out) {
  %original = bitcast <4 x i4> %v to i16
  %r = call <4 x i4> @callee_v4i4(<4 x i4> %v)
  %bits = bitcast <4 x i4> %r to i16
  %first = zext i16 %original to i64
  %second = zext i16 %bits to i64
  store i64 %first, ptr addrspace(1) %out, align 8
  %next = getelementptr i64, ptr addrspace(1) %out, i64 1
  store i64 %second, ptr addrspace(1) %next, align 8
  ret void
}

; Return a vector with a single four-bit lane.
; FIXME: NVPTX reads and writes two bytes for a one-byte vector.
; CHECK-LABEL: .func (.param .align 1 .b8 func_retval0[1]) identity_v1i4(
; CHECK: .param .align 1 .b8 identity_v1i4_param_0[1]
; CHECK-DAG: ld.param.b8 [[BYTE0:%rs[0-9]+]], [identity_v1i4_param_0];
; CHECK-DAG: ld.param.b8 [[BYTE1:%rs[0-9]+]], [identity_v1i4_param_0+1];
; CHECK-DAG: st.param.b8 [func_retval0], [[BYTE0]];
; CHECK-DAG: st.param.b8 [func_retval0+1], [[BYTE1]];
; CHECK: ret;
define <1 x i4> @identity_v1i4(<1 x i4> %v) {
  ret <1 x i4> %v
}

; Return all eight four-bit lanes unchanged.
; FIXME: NVPTX reads and writes 16 bytes for a four-byte vector.
; CHECK-LABEL: .func (.param .align 4 .b8 func_retval0[4]) identity_v8i4(
; CHECK: .param .align 4 .b8 identity_v8i4_param_0[4]
; CHECK-DAG: ld.param.b32 [[W0:%r[0-9]+]], [identity_v8i4_param_0];
; CHECK-DAG: ld.param.b32 [[W1:%r[0-9]+]], [identity_v8i4_param_0+4];
; CHECK-DAG: ld.param.b32 [[W2:%r[0-9]+]], [identity_v8i4_param_0+8];
; CHECK-DAG: ld.param.b32 [[W3:%r[0-9]+]], [identity_v8i4_param_0+12];
; CHECK-DAG: st.param.b32 [func_retval0], [[W0]];
; CHECK-DAG: st.param.b32 [func_retval0+4], [[W1]];
; CHECK-DAG: st.param.b32 [func_retval0+8], [[W2]];
; CHECK-DAG: st.param.b32 [func_retval0+12], [[W3]];
; CHECK: ret;
define <8 x i4> @identity_v8i4(<8 x i4> %v) {
  ret <8 x i4> %v
}

; Read the last of 24 three-bit lanes from bits 5-7 of byte 8.
; FIXME: NVPTX starts the load at byte 40 of a 16-byte parameter.
; CHECK-LABEL: .entry v24i3_param(
; CHECK: .param .align 16 .b8 v24i3_param_param_0[16]
; CHECK: ld.param.v4.b16 {{.*}}, [v24i3_param_param_0+40];
; CHECK: and.b32 {{.*}}, 7;
; CHECK: st.global.b32
; CHECK: ret;
define ptx_kernel void @v24i3_param(<24 x i3> %v, ptr addrspace(1) %out) {
  %e = extractelement <24 x i3> %v, i32 23
  %z = zext i3 %e to i32
  store i32 %z, ptr addrspace(1) %out, align 4
  ret void
}

%pair = type { [2 x <4 x i4>], i32 }

declare %pair @callee_pair(%pair)

; Pass and return two adjacent two-byte vectors followed by an i32.
; FIXME: NVPTX reads and writes four bytes for each two-byte vector.
; The first overlaps the second vector at bytes 2-3, and the second
; overlaps the i32 at bytes 4-5.
; CHECK-LABEL: .func (.param .align 4 .b8 func_retval0[8]) roundtrip_pair(
; CHECK: .param .align 4 .b8 roundtrip_pair_param_0[8]
; CHECK-DAG: ld.param.b32 [[FIRST:%r[0-9]+]], [roundtrip_pair_param_0];
; CHECK-DAG: ld.param.b16 [[SECOND:%r[0-9]+]], [roundtrip_pair_param_0+2];
; CHECK-DAG: ld.param.b16 [[OVERLAP:%r[0-9]+]], [roundtrip_pair_param_0+4];
; CHECK-DAG: ld.param.b32 [[TAIL:%r[0-9]+]], [roundtrip_pair_param_0+4];
; CHECK: .param .align 4 .b8 param0[8];
; CHECK: .param .align 4 .b8 retval0[8];
; CHECK-DAG: st.param.b32 [param0], [[FIRST]];
; CHECK-DAG: st.param.b16 [param0+2], [[SECOND]];
; CHECK-DAG: st.param.b16 [param0+4], [[OVERLAP]];
; CHECK-DAG: st.param.b32 [param0+4], [[TAIL]];
; CHECK: call.uni (retval0), callee_pair, (param0);
; CHECK-DAG: ld.param.b32 [[RET_FIRST:%r[0-9]+]], [retval0];
; CHECK-DAG: ld.param.b16 [[RET_SECOND:%r[0-9]+]], [retval0+2];
; O0-DAG: ld.param.b16 {{%r[0-9]+}}, [retval0+4];
; CHECK-DAG: ld.param.b32 [[RET_TAIL:%r[0-9]+]], [retval0+4];
; CHECK-DAG: st.param.b32 [func_retval0], [[RET_FIRST]];
; CHECK-DAG: st.param.b16 [func_retval0+2], [[RET_SECOND]];
; O0-DAG: st.param.b16 [func_retval0+4], {{%r[0-9]+}};
; CHECK-DAG: st.param.b32 [func_retval0+4], [[RET_TAIL]];
; CHECK: ret;
define %pair @roundtrip_pair(%pair %v) {
  %r = call %pair @callee_pair(%pair %v)
  ret %pair %r
}

%padded_pair = type { [2 x <4 x i3>], i32 }

; Each 12-bit vector takes two bytes. Read lane 3 of the second vector.
; FIXME: NVPTX loads from byte 4, where the i32 starts, instead of byte 2.
; CHECK-LABEL: .func (.param .b32 func_retval0) read_padded_v4i3_pair(
; CHECK: .param .align 4 .b8 read_padded_v4i3_pair_param_0[8]
; CHECK: ld.param.b16 {{%r[0-9]+}}, [read_padded_v4i3_pair_param_0+4];
; CHECK: and.b32 [[LANE:%r[0-9]+]], {{%r[0-9]+}}, 7;
; CHECK: st.param.b32 [func_retval0], [[LANE]];
; CHECK: ret;
define i32 @read_padded_v4i3_pair(%padded_pair %value) {
  %second = extractvalue %padded_pair %value, 0, 1
  %lane = extractelement <4 x i3> %second, i32 3
  %result = zext i3 %lane to i32
  ret i32 %result
}

declare void @take_padded_v4i3_pair(%padded_pair)

; Pass and return this struct.
;   Bytes 0-1       Bytes 2-3       Bytes 4-7
;   <4 x i3>        <4 x i3>        i32
;   <0, 0, 0, 0>    <0, 0, 0, 1>    0
; FIXME: NVPTX writes the second vector to bytes 2-5 instead of 2-3.
; Writing the i32 then erases the 1 in byte 5.
; CHECK-LABEL: .func (.param .align 4 .b8 func_retval0[8]) pass_and_return_padded_v4i3_pair()
; CHECK: .param .align 4 .b8 param0[8];
; CHECK-DAG: st.param.b32 [param0], 0;
; CHECK-DAG: st.param.b16 [param0+2], 0;
; The store at offset 4 writes the last two lanes (0, 1) together.
; The 1 is in the second byte, so it sets bit 8 (2^8 = 256).
; CHECK-DAG: st.param.b16 [param0+4], 256;
; CHECK-DAG: st.param.b32 [param0+4], 0;
; CHECK: call.uni take_padded_v4i3_pair, (param0);
; CHECK-DAG: st.param.b32 [func_retval0], 0;
; CHECK-DAG: st.param.b16 [func_retval0+2], 0;
; On return, NVPTX writes 256 then 0 at -O0. At -O3, it writes only 0.
; O0-DAG: st.param.b16 [func_retval0+4], 256;
; CHECK-DAG: st.param.b32 [func_retval0+4], 0;
; CHECK: ret;
define %padded_pair @pass_and_return_padded_v4i3_pair() {
  %second = insertelement <4 x i3> zeroinitializer, i3 1, i32 3
  %value = insertvalue %padded_pair zeroinitializer, <4 x i3> %second, 0, 1
  call void @take_padded_v4i3_pair(%padded_pair %value)
  ret %padded_pair %value
}

declare void @take_byval_v4i3_pair(ptr byval([2 x <4 x i3>]) align 4)

; Copy a four-byte array of two 12-bit vectors by value.
; FIXME: NVPTX merges the two vectors into <8 x i3> and copies only three bytes.
; CHECK-LABEL: .func copy_byval_v4i3_pair(
; CHECK: .param .align 4 .b8 copy_byval_v4i3_pair_param_0[4]
; CHECK-DAG: ld.param.b16 {{%r[0-9]+}}, [copy_byval_v4i3_pair_param_0];
; CHECK-DAG: ld.param.b8 {{%r[0-9]+}}, [copy_byval_v4i3_pair_param_0+2];
; CHECK: .param .align 4 .b8 param0[4];
; CHECK-DAG: st.param.b16 [param0], {{%r[0-9]+}};
; CHECK-DAG: st.param.b8 [param0+2], {{%r[0-9]+}};
; CHECK: call.uni take_byval_v4i3_pair, (param0);
; CHECK: ret;
define void @copy_byval_v4i3_pair(ptr byval([2 x <4 x i3>]) align 4 %p) {
  call void @take_byval_v4i3_pair(ptr byval([2 x <4 x i3>]) align 4 %p)
  ret void
}

declare void @take_byval_v4i4_pair(ptr byval([2 x <4 x i4>]) align 4)

; Copy an array of two 16-bit vectors by value with four-byte alignment.
; CHECK-LABEL: .func copy_byval_v4i4_pair(
; CHECK: .param .align 4 .b8 copy_byval_v4i4_pair_param_0[4]
; CHECK: .param .align 4 .b8 param0[4];
; O0-DAG: ld.param.b16 [[LOW:%rs[0-9]+]], [copy_byval_v4i4_pair_param_0];
; O0-DAG: st.param.b16 [param0], [[LOW]];
; O0-DAG: ld.param.b16 [[HIGH:%rs[0-9]+]], [copy_byval_v4i4_pair_param_0+2];
; O0-DAG: st.param.b16 [param0+2], [[HIGH]];
; O3: ld.param.b32 [[WORD:%r[0-9]+]], [copy_byval_v4i4_pair_param_0];
; O3: st.param.b32 [param0], [[WORD]];
; CHECK: call.uni take_byval_v4i4_pair, (param0);
; CHECK: ret;
define void @copy_byval_v4i4_pair(ptr byval([2 x <4 x i4>]) align 4 %p) {
  call void @take_byval_v4i4_pair(ptr byval([2 x <4 x i4>]) align 4 %p)
  ret void
}
