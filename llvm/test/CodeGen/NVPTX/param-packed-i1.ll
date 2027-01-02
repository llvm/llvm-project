; NOTE: Do not autogenerate. The NVPTX check generator skips parameter
; declarations. We need to check their sizes as well as the memory accesses.
; Related: https://github.com/modular/modular/issues/7480
; Catch loads that use the lane index as a byte offset.
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_50 -O0 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O0 \
; RUN:   --implicit-check-not='ld.param{{.*}}[{{(lane[0-9]+_v[0-9]+i1|all_lanes_v8i1|single_lane_vector)_param_0|compare_masked_pair_param_2}}+'
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_50 -O3 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O3 \
; RUN:   --implicit-check-not='ld.param{{.*}}[{{(lane[0-9]+_v[0-9]+i1|all_lanes_v8i1|single_lane_vector)_param_0|compare_masked_pair_param_2}}+'
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_50 -O0 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O0 \
; RUN:   --implicit-check-not='ld.param{{.*}}[{{(lane[0-9]+_v[0-9]+i1|all_lanes_v8i1|single_lane_vector)_param_0|compare_masked_pair_param_2}}+'
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_50 -O3 -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,O3 \
; RUN:   --implicit-check-not='ld.param{{.*}}[{{(lane[0-9]+_v[0-9]+i1|all_lanes_v8i1|single_lane_vector)_param_0|compare_masked_pair_param_2}}+'
; RUN: %if ptxas %{ llc < %s -mtriple=nvptx64 -mcpu=sm_50 -O0 -verify-machineinstrs | %ptxas-verify %}

; Check the parameter sizes declared for the external functions called below.
; CHECK-DAG: .extern .func (.param .align 2 .b8 func_retval0[2]) callee_v9i1
; CHECK-DAG: .param .align 2 .b8 callee_v9i1_param_0[2]
; CHECK-DAG: .extern .func (.param .align 2 .b8 func_retval0[4]) callee_v8_pair
; CHECK-DAG: .param .align 2 .b8 callee_v8_pair_param_0[4]
; CHECK-DAG: .extern .func (.param .align 2 .b8 func_retval0[2]) callee_v16i1
; CHECK-DAG: .param .align 2 .b8 callee_v16i1_param_0[2]
; CHECK-DAG: .param .align 4 .b8 take_padded_v9_pair_param_0[8]
; CHECK-DAG: .param .align 4 .b8 take_byval_v9_pair_param_0[4]
; CHECK-DAG: .param .align 4 .b8 take_byval_v16_pair_param_0[4]
; CHECK-DAG: .param .align 2 .b8 take_byval_2xi1_param_0[2]
; CHECK-DAG: .param .align 2 .b8 take_byval_2xi3_param_0[2]

; Read lane 1 of a two-lane Boolean vector stored in one byte.
; CHECK-LABEL: .entry lane1_v2i1(
; CHECK: .b8 lane1_v2i1_param_0[1]
; CHECK: ld.param.b8 [[V2:%[a-z0-9]+]], [lane1_v2i1_param_0];
; CHECK: shr.u16 [[S2:%rs[0-9]+]], [[V2]], 1;
; CHECK: cvt.u32.u16 [[R2:%r[0-9]+]], [[S2]];
; CHECK: and.b32 [[B2:%r[0-9]+]], [[R2]], 1;
; CHECK: st.global.b32 [{{%r[d]?[0-9]+}}], [[B2]];
; CHECK: ret;
define ptx_kernel void @lane1_v2i1(<2 x i1> %value, ptr addrspace(1) %output) {
  %lane = extractelement <2 x i1> %value, i32 1
  %result = zext i1 %lane to i32
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Read lane 7 of an eight-lane Boolean vector stored in one byte.
; CHECK-LABEL: .entry lane7_v8i1(
; CHECK: .b8 lane7_v8i1_param_0[1]
; CHECK: ld.param.b8 [[V8:%[a-z0-9]+]], [lane7_v8i1_param_0];
; CHECK: shr.u16 [[S8:%rs[0-9]+]], [[V8]], 7;
; CHECK: cvt.u32.u16 [[R8:%r[0-9]+]], [[S8]];
; CHECK: st.global.b32 [{{%r[d]?[0-9]+}}], [[R8]];
; CHECK: ret;
define ptx_kernel void @lane7_v8i1(<8 x i1> %value, ptr addrspace(1) %output) {
  %lane = extractelement <8 x i1> %value, i32 7
  %result = zext i1 %lane to i32
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Read lane 8 of a nine-lane Boolean vector, crossing into the second byte.
; CHECK-LABEL: .entry lane8_v9i1(
; CHECK: .b8 lane8_v9i1_param_0[2]
; CHECK: ld.param.b16 [[V9:%rs[0-9]+]], [lane8_v9i1_param_0];
; CHECK: shr.u16 [[S9:%rs[0-9]+]], [[V9]], 8;
; CHECK: cvt.u32.u16 [[R9:%r[0-9]+]], [[S9]];
; CHECK: st.global.b32 [{{%r[d]?[0-9]+}}], [[R9]];
; CHECK: ret;
define ptx_kernel void @lane8_v9i1(<9 x i1> %value, ptr addrspace(1) %output) {
  %lane = extractelement <9 x i1> %value, i32 8
  %result = zext i1 %lane to i32
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Read lane 15 of a 16-lane Boolean vector stored in two bytes.
; CHECK-LABEL: .entry lane15_v16i1(
; CHECK: .b8 lane15_v16i1_param_0[2]
; CHECK: ld.param.b16 [[V16:%rs[0-9]+]], [lane15_v16i1_param_0];
; CHECK: shr.u16 [[S16:%rs[0-9]+]], [[V16]], 15;
; CHECK: cvt.u32.u16 [[R16:%r[0-9]+]], [[S16]];
; CHECK: st.global.b32 [{{%r[d]?[0-9]+}}], [[R16]];
; CHECK: ret;
define ptx_kernel void @lane15_v16i1(<16 x i1> %value, ptr addrspace(1) %output) {
  %lane = extractelement <16 x i1> %value, i32 15
  %result = zext i1 %lane to i32
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Read lane 31 of a 32-lane Boolean vector stored in four bytes.
; CHECK-LABEL: .entry lane31_v32i1(
; CHECK: .b8 lane31_v32i1_param_0[4]
; CHECK: ld.param.b32 [[V32:%r[0-9]+]], [lane31_v32i1_param_0];
; CHECK: shr.u32 [[S32:%r[0-9]+]], [[V32]], 31;
; CHECK: st.global.b32 [{{%r[d]?[0-9]+}}], [[S32]];
; CHECK: ret;
define ptx_kernel void @lane31_v32i1(<32 x i1> %value, ptr addrspace(1) %output) {
  %lane = extractelement <32 x i1> %value, i32 31
  %result = zext i1 %lane to i32
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Read lane 63 of a 64-lane Boolean vector stored in eight bytes.
; CHECK-LABEL: .entry lane63_v64i1(
; CHECK: .b8 lane63_v64i1_param_0[8]
; CHECK: ld.param.b64 [[V64:%rd[0-9]+]], [lane63_v64i1_param_0];
; CHECK: shr.u64 [[S64:%rd[0-9]+]], [[V64]], 63;
; CHECK: st.global.b32 [{{%r[d]?[0-9]+}}], [[S64]];
; CHECK: ret;
define ptx_kernel void @lane63_v64i1(<64 x i1> %value, ptr addrspace(1) %output) {
  %lane = extractelement <64 x i1> %value, i32 63
  %result = zext i1 %lane to i32
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Read all eight Boolean lanes and store their bits as one byte.
; CHECK-LABEL: .entry all_lanes_v8i1(
; CHECK: .b8 all_lanes_v8i1_param_0[1]
; CHECK: ld.param.b8 [[BYTE:%rs[0-9]+]], [all_lanes_v8i1_param_0];
; CHECK: st.global.b8 [{{%r[d]?[0-9]+}}], [[BYTE]];
; CHECK: ret;
define ptx_kernel void @all_lanes_v8i1(<8 x i1> %value, ptr addrspace(1) %output) {
  %byte = bitcast <8 x i1> %value to i8
  store i8 %byte, ptr addrspace(1) %output, align 1
  ret void
}

; Load scalar and vector fields from their separate positions in a struct.
; CHECK-LABEL: .entry mixed_scalar_vector(
; CHECK: .b8 mixed_scalar_vector_param_0[8]
; CHECK-DAG: ld.param.b8 {{%[a-z0-9]+}}, [mixed_scalar_vector_param_0];
; CHECK-DAG: ld.param.b8 {{%[a-z0-9]+}}, [mixed_scalar_vector_param_0+1];
; CHECK-DAG: ld.param.b32 {{%[a-z0-9]+}}, [mixed_scalar_vector_param_0+4];
; CHECK: st.global.b32
; CHECK: ret;
define ptx_kernel void @mixed_scalar_vector({ i1, <8 x i1>, i32 } %value, ptr addrspace(1) %output) {
  %scalar = extractvalue { i1, <8 x i1>, i32 } %value, 0
  %vector = extractvalue { i1, <8 x i1>, i32 } %value, 1
  %tail = extractvalue { i1, <8 x i1>, i32 } %value, 2
  %byte = bitcast <8 x i1> %vector to i8
  %v = zext i8 %byte to i32
  %s = select i1 %scalar, i32 1000, i32 0
  %sum = add i32 %v, %s
  %result = add i32 %sum, %tail
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Return 17 true values in three bytes, with one byte of padding.
; CHECK-LABEL: .func (.param .align 4 .b8 func_retval0[4]) return_v17i1()
; CHECK-DAG: st.param.b16 [func_retval0], 65535;
; CHECK-DAG: st.param.b8 [func_retval0+2], 1;
; CHECK: ret;
define <17 x i1> @return_v17i1() {
  ret <17 x i1> splat (i1 true)
}

; Pass and return nine Boolean lanes using two bytes.
; CHECK-LABEL: .func (.param .align 2 .b8 func_retval0[2]) roundtrip_v9i1(
; CHECK: .b8 roundtrip_v9i1_param_0[2]
; CHECK: ld.param.b16 [[ARG:%rs[0-9]+]], [roundtrip_v9i1_param_0];
; CHECK: .b8 param0[2];
; CHECK: .b8 retval0[2];
; CHECK: st.param.b16 [param0], [[ARG]];
; CHECK: call.uni (retval0), callee_v9i1, (param0);
; CHECK: ld.param.b16 [[RET:%rs[0-9]+]], [retval0];
; CHECK: and.b16 [[BITS:%rs[0-9]+]], [[RET]], 511;
; CHECK: st.param.b16 [func_retval0], [[BITS]];
; CHECK: ret;
define <9 x i1> @roundtrip_v9i1(<9 x i1> %value) {
  %result = call <9 x i1> @callee_v9i1(<9 x i1> %value)
  ret <9 x i1> %result
}

declare <9 x i1> @callee_v9i1(<9 x i1>)

%v8_pair = type { <8 x i1>, <8 x i1>, i16 }

declare %v8_pair @callee_v8_pair(%v8_pair)

; { <8 x i1>, <8 x i1>, i16 }
; Byte 0      First Boolean vector
; Byte 1      Second Boolean vector
; Bytes 2-3   i16
;
; At -O3, LLVM can load and store both vectors together.
; CHECK-LABEL: .func (.param .align 2 .b8 func_retval0[4]) roundtrip_v8_pair(
; CHECK: .align 2 .b8 roundtrip_v8_pair_param_0[4]
; O0-DAG: ld.param.b8 [[LO:%rs[0-9]+]], [roundtrip_v8_pair_param_0];
; O0-DAG: ld.param.b8 [[HI:%rs[0-9]+]], [roundtrip_v8_pair_param_0+1];
; O3-DAG: ld.param.b16 [[PAIR:%rs[0-9]+]], [roundtrip_v8_pair_param_0];
; CHECK-DAG: ld.param.b16 [[TAIL:%rs[0-9]+]], [roundtrip_v8_pair_param_0+2];
; CHECK: .align 2 .b8 param0[4];
; CHECK: .align 2 .b8 retval0[4];
; O0-DAG: st.param.b8 [param0], [[LO]];
; O0-DAG: st.param.b8 [param0+1], [[HI]];
; O3-DAG: st.param.b16 [param0], [[PAIR]];
; CHECK-DAG: st.param.b16 [param0+2], [[TAIL]];
; CHECK: call.uni (retval0), callee_v8_pair, (param0);
; CHECK-DAG: ld.param.b8 [[RETLO:%rs[0-9]+]], [retval0];
; CHECK-DAG: ld.param.b8 [[RETHI:%rs[0-9]+]], [retval0+1];
; CHECK-DAG: ld.param.b16 [[RETTAIL:%rs[0-9]+]], [retval0+2];
; CHECK-DAG: st.param.b8 [func_retval0], [[RETLO]];
; CHECK-DAG: st.param.b8 [func_retval0+1], [[RETHI]];
; CHECK-DAG: st.param.b16 [func_retval0+2], [[RETTAIL]];
; CHECK: ret;
define %v8_pair @roundtrip_v8_pair(%v8_pair %value) {
  %result = call %v8_pair @callee_v8_pair(%v8_pair %value)
  ret %v8_pair %result
}

; { [2 x <9 x i1>], i32 }
; Bytes 0-1   First Boolean vector (9 bits + 7 padding bits)
; Bytes 2-3   Second Boolean vector (9 bits + 7 padding bits)
; Bytes 4-7   i32
;
; Check that LLVM reads the second vector at byte offset 2.
; CHECK-LABEL: .func (.param .b32 func_retval0) read_padded_v9_pair(
; CHECK: .param .align 4 .b8 read_padded_v9_pair_param_0[8]
; CHECK: ld.param.b16 [[FIELD:%r[0-9]+]], [read_padded_v9_pair_param_0+2];
; CHECK: and.b32 [[BIT:%r[0-9]+]], [[FIELD]], 1;
; CHECK: st.param.b32 [func_retval0], [[BIT]];
; CHECK: ret;
define i32 @read_padded_v9_pair({ [2 x <9 x i1>], i32 } %value) {
  %second = extractvalue { [2 x <9 x i1>], i32 } %value, 0, 1
  %lane = extractelement <9 x i1> %second, i32 0
  %result = zext i1 %lane to i32
  ret i32 %result
}

%padded_v9_pair = type { [2 x <9 x i1>], i32 }

declare void @take_padded_v9_pair(%padded_v9_pair)

; { [2 x <9 x i1>], i32 }
; Bytes 0-1   First Boolean vector (all lanes false)
; Bytes 2-3   Second Boolean vector (only lane 0 is true)
; Bytes 4-7   i32 (0)
;
; The second vector starts at byte 2, so its first lane is at bit 16.
; Check that this bit is preserved when passing and returning the struct.
; CHECK-LABEL: .func (.param .align 4 .b8 func_retval0[8]) pass_and_return_padded_v9_pair()
; CHECK: .param .align 4 .b8 param0[8];
; O0-DAG: st.param.b16 [param0], 0;
; O0-DAG: st.param.b16 [param0+2], 1;
; O3-DAG: st.param.b32 [param0], 65536;
; CHECK-DAG: st.param.b32 [param0+4], 0;
; CHECK: call.uni take_padded_v9_pair, (param0);
; O0-DAG: st.param.b16 [func_retval0], 0;
; O0-DAG: st.param.b16 [func_retval0+2], 1;
; O3-DAG: st.param.b32 [func_retval0], 65536;
; CHECK-DAG: st.param.b32 [func_retval0+4], 0;
; CHECK: ret;
define %padded_v9_pair @pass_and_return_padded_v9_pair() {
  %second = insertelement <9 x i1> zeroinitializer, i1 true, i32 0
  %value = insertvalue %padded_v9_pair zeroinitializer, <9 x i1> %second, 0, 1
  call void @take_padded_v9_pair(%padded_v9_pair %value)
  ret %padded_v9_pair %value
}

; A one-lane Boolean vector already uses the correct one-byte access.
; Keep this behavior unchanged.
; CHECK-LABEL: .entry single_lane_vector(
; CHECK: .b8 single_lane_vector_param_0[1]
; CHECK: ld.param.b8 {{.*}}, [single_lane_vector_param_0];
; CHECK: st.global.b32
; CHECK: ret;
define ptx_kernel void @single_lane_vector(<1 x i1> %value, ptr addrspace(1) %output) {
  %lane = extractelement <1 x i1> %value, i32 0
  %result = zext i1 %lane to i32
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Load two Boolean vectors from a nested array, respecting field padding.
; CHECK-LABEL: .entry nested_vector_array(
; CHECK: .b8 nested_vector_array_param_0[12]
; CHECK-DAG: ld.param.b8 {{%[a-z0-9]+}}, [nested_vector_array_param_0];
; CHECK-DAG: ld.param.b16 {{%[a-z0-9]+}}, [nested_vector_array_param_0+2];
; CHECK-DAG: ld.param.b16 {{%[a-z0-9]+}}, [nested_vector_array_param_0+4];
; CHECK-DAG: ld.param.b32 {{%[a-z0-9]+}}, [nested_vector_array_param_0+8];
; CHECK: st.global.b32
; CHECK: ret;
define ptx_kernel void @nested_vector_array({ i8, [2 x <16 x i1>], i32 } %value, ptr addrspace(1) %output) {
  %head = extractvalue { i8, [2 x <16 x i1>], i32 } %value, 0
  %first = extractvalue { i8, [2 x <16 x i1>], i32 } %value, 1, 0
  %second = extractvalue { i8, [2 x <16 x i1>], i32 } %value, 1, 1
  %tail = extractvalue { i8, [2 x <16 x i1>], i32 } %value, 2
  %first_bits = bitcast <16 x i1> %first to i16
  %second_bits = bitcast <16 x i1> %second to i16
  %a = zext i16 %first_bits to i32
  %b = zext i16 %second_bits to i32
  %c = zext i8 %head to i32
  %sum0 = add i32 %a, %b
  %sum1 = add i32 %sum0, %c
  %result = add i32 %sum1, %tail
  store i32 %result, ptr addrspace(1) %output, align 4
  ret void
}

; Use a returned Boolean vector as an integer without crashing the compiler.
; CHECK-LABEL: .entry returned_bits_v16i1(
; CHECK: .b8 returned_bits_v16i1_param_0[2]
; CHECK-DAG: ld.param.b8 {{%rs[0-9]+}}, [returned_bits_v16i1_param_0];
; CHECK-DAG: ld.param.b8 {{%rs[0-9]+}}, [returned_bits_v16i1_param_0+1];
; CHECK: .b8 param0[2];
; CHECK: .b8 retval0[2];
; CHECK-DAG: st.param.b8 [param0], {{%rs[0-9]+}};
; CHECK-DAG: st.param.b8 [param0+1], {{%rs[0-9]+}};
; CHECK: call.uni (retval0), callee_v16i1, (param0);
; CHECK-DAG: ld.param.b8 {{%rs[0-9]+}}, [retval0];
; CHECK-DAG: ld.param.b8 {{%rs[0-9]+}}, [retval0+1];
; CHECK: st.global.b64
; CHECK: st.global.b64
; CHECK: ret;
define ptx_kernel void @returned_bits_v16i1(<16 x i1> %value, ptr addrspace(1) %output) {
  %original = bitcast <16 x i1> %value to i16
  %result = call <16 x i1> @callee_v16i1(<16 x i1> %value)
  %bits = bitcast <16 x i1> %result to i16
  %first = zext i16 %original to i64
  %second = zext i16 %bits to i64
  store i64 %first, ptr addrspace(1) %output, align 8
  %next = getelementptr i64, ptr addrspace(1) %output, i64 1
  store i64 %second, ptr addrspace(1) %next, align 8
  ret void
}

declare <16 x i1> @callee_v16i1(<16 x i1>)

declare void @take_byval_v9_pair(ptr byval([2 x <9 x i1>]) align 4)

; Pass a four-byte array of two 9-lane Boolean vectors by value.
; CHECK-LABEL: .func copy_byval_v9_pair(
; CHECK: .param .align 4 .b8 copy_byval_v9_pair_param_0[4]
; CHECK: .param .align 4 .b8 param0[4];
; CHECK-DAG: ld.param.b16 [[FIRST:%rs[0-9]+]], [copy_byval_v9_pair_param_0];
; CHECK-DAG: st.param.b16 [param0], [[FIRST]];
; CHECK-DAG: ld.param.b16 [[LAST:%rs[0-9]+]], [copy_byval_v9_pair_param_0+2];
; CHECK-DAG: st.param.b16 [param0+2], [[LAST]];
; CHECK: call.uni take_byval_v9_pair, (param0);
; CHECK: ret;
define void @copy_byval_v9_pair(ptr byval([2 x <9 x i1>]) align 4 %p) {
  call void @take_byval_v9_pair(ptr byval([2 x <9 x i1>]) align 4 %p)
  ret void
}

declare void @take_byval_v16_pair(ptr byval([2 x <16 x i1>]) align 4)

; Pass an array of two 16-lane Boolean vectors by value.
; Check for four 8-bit load/store pairs at -O0 and one 32-bit pair at -O3.
; CHECK-LABEL: .func copy_byval_v16_pair(
; CHECK: .param .align 4 .b8 copy_byval_v16_pair_param_0[4]
; CHECK: .param .align 4 .b8 param0[4];
; O0-DAG: ld.param.b8 [[BYTE0:%[a-z0-9]+]], [copy_byval_v16_pair_param_0];
; O0-DAG: st.param.b8 [param0], [[BYTE0]];
; O0-DAG: ld.param.b8 [[BYTE1:%[a-z0-9]+]], [copy_byval_v16_pair_param_0+1];
; O0-DAG: st.param.b8 [param0+1], [[BYTE1]];
; O0-DAG: ld.param.b8 [[BYTE2:%[a-z0-9]+]], [copy_byval_v16_pair_param_0+2];
; O0-DAG: st.param.b8 [param0+2], [[BYTE2]];
; O0-DAG: ld.param.b8 [[BYTE3:%[a-z0-9]+]], [copy_byval_v16_pair_param_0+3];
; O0-DAG: st.param.b8 [param0+3], [[BYTE3]];
; O3: ld.param.b32 [[WORD:%[a-z0-9]+]], [copy_byval_v16_pair_param_0];
; O3: st.param.b32 [param0], [[WORD]];
; CHECK: call.uni take_byval_v16_pair, (param0);
; CHECK: ret;
define void @copy_byval_v16_pair(ptr byval([2 x <16 x i1>]) align 4 %p) {
  call void @take_byval_v16_pair(ptr byval([2 x <16 x i1>]) align 4 %p)
  ret void
}

declare void @take_byval_2xi1(ptr byval([2 x i1]) align 2)

; Each i1 in the array occupies a byte. Copy both bytes to the callee.
; CHECK-LABEL: .func copy_byval_2xi1(
; CHECK: .param .align 2 .b8 copy_byval_2xi1_param_0[2]
; CHECK: .param .align 2 .b8 param0[2];
; CHECK: ld.param.v2.b8 {[[I1_PAIR:%rs[0-9]+, %rs[0-9]+]]}, [copy_byval_2xi1_param_0];
; CHECK: st.param.v2.b8 [param0], {[[I1_PAIR]]};
; CHECK: call.uni take_byval_2xi1, (param0);
; CHECK: ret;
define void @copy_byval_2xi1(ptr byval([2 x i1]) align 2 %p) {
  call void @take_byval_2xi1(ptr byval([2 x i1]) align 2 %p)
  ret void
}

declare void @take_byval_2xi3(ptr byval([2 x i3]) align 2)

; Keep the two i3 elements in separate bytes when copying the array by value.
; CHECK-LABEL: .func copy_byval_2xi3(
; CHECK: .param .align 2 .b8 copy_byval_2xi3_param_0[2]
; CHECK: .param .align 2 .b8 param0[2];
; CHECK: ld.param.v2.b8 {[[I3_PAIR:%rs[0-9]+, %rs[0-9]+]]}, [copy_byval_2xi3_param_0];
; CHECK: st.param.v2.b8 [param0], {[[I3_PAIR]]};
; CHECK: call.uni take_byval_2xi3, (param0);
; CHECK: ret;
define void @copy_byval_2xi3(ptr byval([2 x i3]) align 2 %p) {
  call void @take_byval_2xi3(ptr byval([2 x i3]) align 2 %p)
  ret void
}

; Compare two pairs of integers and keep the lanes enabled by the mask.
; The mask and the returned pair of Booleans each fit in one byte.
; CHECK-LABEL: .func (.param .align 1 .b8 func_retval0[1]) compare_masked_pair(
; CHECK: .param .align 8 .b8 compare_masked_pair_param_0[8]
; CHECK: .param .align 8 .b8 compare_masked_pair_param_1[8]
; CHECK: .param .align 1 .b8 compare_masked_pair_param_2[1]
; CHECK: ld.param.v2.b32 {{.*}}, [compare_masked_pair_param_0];
; CHECK: ld.param.v2.b32 {{.*}}, [compare_masked_pair_param_1];
; CHECK: ld.param.b8 [[MASK:%rs[0-9]+]], [compare_masked_pair_param_2];
; CHECK: shr.u16 {{%rs[0-9]+}}, [[MASK]], 1;
; CHECK: and.b16 [[PAIR:%rs[0-9]+]], {{%rs[0-9]+}}, 3;
; CHECK-NOT: [func_retval0+
; CHECK: st.param.b8 [func_retval0], [[PAIR]];
; CHECK-NOT: [func_retval0+
; CHECK: ret;
define <2 x i1> @compare_masked_pair(<2 x i32> %a, <2 x i32> %b, <2 x i1> %mask) {
  %equal = icmp eq <2 x i32> %a, %b
  %result = and <2 x i1> %equal, %mask
  ret <2 x i1> %result
}
