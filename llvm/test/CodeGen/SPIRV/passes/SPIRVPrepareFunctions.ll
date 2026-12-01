; RUN: opt -S -passes=spirv-prepare-functions -mtriple=spirv64-unknown-unknown < %s | FileCheck %s

@fp = global ptr addrspace(4) @callback
; CHECK: @fp = global ptr addrspace(4) @callback
; CHECK-DAG: @[[#MEMSET_ZERO0:]] = internal addrspace(2) constant [4 x i8] zeroinitializer, align 4
; CHECK-DAG: @[[#MEMSET_ZERO1:]] = internal addrspace(2) constant [4 x i8] zeroinitializer, align 8
; CHECK-DAG: @[[#MEMSET_VAL:]] = internal addrspace(2) constant [3 x i8] c"\15\15\15", align 4

; @llvm.bswap.* is replaced with a call to a SPIR-V helper function whose
; body implements the byte-swap with shifts/masks/ors.
define i32 @bswap_i32(i32 %x) {
; CHECK-LABEL: define i32 @bswap_i32(
; CHECK: call i32 @spirv.llvm_bswap_i32(i32 %x)
  %r = call i32 @llvm.bswap.i32(i32 %x)
  ret i32 %r
}

; @llvm.fshl is wrapped in a generated SPIR-V helper function.
define i32 @fshl_i32(i32 %a, i32 %b, i32 %c) {
; CHECK-LABEL: define i32 @fshl_i32(
; CHECK: call i32 @spirv.llvm_fshl_i32(i32 %a, i32 %b, i32 %c)
  %r = call i32 @llvm.fshl.i32(i32 %a, i32 %b, i32 %c)
  ret i32 %r
}

; @llvm.fshr is wrapped in a generated SPIR-V helper function.
define i32 @fshr_i32(i32 %a, i32 %b, i32 %c) {
; CHECK-LABEL: define i32 @fshr_i32(
; CHECK: call i32 @spirv.llvm_fshr_i32(i32 %a, i32 %b, i32 %c)
  %r = call i32 @llvm.fshr.i32(i32 %a, i32 %b, i32 %c)
  ret i32 %r
}

; Parameter attributes of the original intrinsic are propagated
; to the generated SPIR-V.
define void @memset_attrs(ptr %p, i8 %v, i32 %n) {
; CHECK-LABEL: define void @memset_attrs(
  call void @llvm.memset.p0.i32(ptr nocapture writeonly %p, i8 %v, i32 %n, i1 false)
  ret void
}

; Constant-value, constant-length memset and memset.inline are lowered to
; UniformConstant globals + memcpy, and zero-sized memsets are erased.
define void @const_memset(ptr %p, ptr %q) {
; CHECK-LABEL: define void @const_memset(
; CHECK-NEXT:    call void @llvm.memcpy.p0.p2.i32(ptr align 4 %p, ptr addrspace(2) align 4 @[[#MEMSET_ZERO0]], i32 4, i1 false)
; CHECK-NEXT:    call void @llvm.memcpy.inline.p0.p2.i32(ptr align 8 %q, ptr addrspace(2) align 8 @[[#MEMSET_ZERO1]], i32 4, i1 false)
; CHECK-NEXT:    call void @llvm.memcpy.p0.p2.i32(ptr align 4 %p, ptr addrspace(2) align 4 @[[#MEMSET_VAL]], i32 3, i1 true)
; CHECK-NEXT:    ret void
  call void @llvm.memset.p0.i32(ptr align 4 %p, i8 0, i32 4, i1 false)
  call void @llvm.memset.inline.p0.i32(ptr align 8 %q, i8 0, i32 4, i1 false)
  call void @llvm.memset.p0.i32(ptr align 4 %p, i8 21, i32 3, i1 true)
  call void @llvm.memset.p0.i32(ptr align 4 %p, i8 21, i32 0, i1 false)
  ret void
}

; @fp keeps pointing at @callback across the clone/rename via RAUW.
; CHECK-LABEL: define void @caller(
; CHECK: %ptr = load ptr addrspace(4), ptr @fp
; CHECK: call addrspace(4) i32 %ptr(i32 0), !spv.mutated_callsite ![[#MUTATED_CS:]]
define void @caller() {
  %ptr = load ptr addrspace(4), ptr @fp
  %r = call addrspace(4) { float, float } %ptr(i32 0)
  ret void
}

; The bswap helper is materialized with the standard shift/mask/or unrolling.
; CHECK-LABEL: define i32 @spirv.llvm_bswap_i32(i32 %0)
; CHECK-DAG:   shl i32 %0, 24
; CHECK-DAG:   shl i32 %0, 8
; CHECK-DAG:   lshr i32 %0, 8
; CHECK-DAG:   lshr i32 %0, 24
; CHECK-DAG:   and i32 {{.*}}, 16711680
; CHECK-DAG:   and i32 {{.*}}, 65280
; CHECK:       ret i32

; The fshl helper is materialized once with the spir_func calling convention
; and computes the rotate body in terms of urem/shl/sub/lshr/or.
; CHECK-LABEL: define spir_func i32 @spirv.llvm_fshl_i32(i32 %0, i32 %1, i32 %2)
; CHECK:       %[[#MOD:]] = urem i32 %2, 32
; CHECK:       %[[#A:]]   = shl i32 %0, %[[#MOD]]
; CHECK:       %[[#SUB:]] = sub i32 32, %[[#MOD]]
; CHECK:       %[[#B:]]   = lshr i32 %1, %[[#SUB]]
; CHECK:       %[[#OR:]]  = or i32 %[[#A]], %[[#B]]
; CHECK:       ret i32 %[[#OR]]

; The fshr helper mirrors fshl but shifts the LSB operand right first.
; CHECK-LABEL: define spir_func i32 @spirv.llvm_fshr_i32(i32 %0, i32 %1, i32 %2)
; CHECK:       %[[#MOD:]] = urem i32 %2, 32
; CHECK:       %[[#A:]]   = lshr i32 %1, %[[#MOD]]
; CHECK:       %[[#SUB:]] = sub i32 32, %[[#MOD]]
; CHECK:       %[[#B:]]   = shl i32 %0, %[[#SUB]]
; CHECK:       %[[#OR:]]  = or i32 %[[#A]], %[[#B]]
; CHECK:       ret i32 %[[#OR]]

; The memset helper definition carries the destination attributes propagated
; from the original @llvm.memset intrinsic.
; CHECK-LABEL: define void @spirv.llvm_memset_p0_i32(
; CHECK-SAME:    ptr writeonly {{.*}}captures(none) %dest,

declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1)
declare void @llvm.memset.inline.p0.i32(ptr nocapture writeonly, i8, i32, i1)
declare i32 @llvm.bswap.i32(i32)
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.fshr.i32(i32, i32, i32)

; CHECK-LABEL: define i32 @callback(
define { float, float } @callback({ float, float } %x) addrspace(4) {
  ret { float, float } %x
}

; nofpclass is dropped from the i32 placeholders and kept elsewhere.
; CHECK-LABEL: define void @nofpclass_caller(
; CHECK: call noundef i32 @nofpclass_callee(i32 noundef %x, float nofpclass(nan) %f)
; CHECK: call i32 %fp(i32 %x), !spv.mutated_callsite
define void @nofpclass_caller(ptr %fp, [2 x float] %x, float %f) {
  %r = call noundef nofpclass(nan) [2 x float] @nofpclass_callee([2 x float] noundef nofpclass(nan) %x, float nofpclass(nan) %f)
  %s = call nofpclass(nan) [2 x float] %fp([2 x float] nofpclass(nan) %x)
  ret void
}

; CHECK-LABEL: define noundef i32 @nofpclass_callee(i32 noundef %a, float nofpclass(nan) %f)
define noundef nofpclass(nan) [2 x float] @nofpclass_callee([2 x float] noundef nofpclass(nan) %a, float nofpclass(nan) %f) {
  ret [2 x float] %a
}

; CHECK-DAG: ![[#MUTATED_CS]] = !{!"spv.mutated_callsite.caller.0"}
; CHECK-DAG: !spv.cloned_funcs = !{![[#CLONED:]], ![[#]], ![[#]]}
; CHECK-DAG: ![[#CLONED]] = !{!"callback", ![[#RET:]], ![[#ARG:]]}
; CHECK-DAG: ![[#RET]] = !{i32 -1, { float, float } zeroinitializer}
; CHECK-DAG: ![[#ARG]] = !{i32 0, { float, float } zeroinitializer}
