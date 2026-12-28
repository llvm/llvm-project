; RUN: opt -S -passes=spirv-prepare-functions -mtriple=spirv64-unknown-unknown < %s | FileCheck %s

@fp = global ptr addrspace(4) @callback
; CHECK: @fp = global ptr addrspace(4) @callback

; @llvm.bswap.* is expanded in place with shifts/masks/ors.
define i32 @bswap_i32(i32 %x) {
; CHECK-LABEL: define i32 @bswap_i32(
; CHECK-DAG:   shl i32 %x, 24
; CHECK-DAG:   shl i32 %x, 8
; CHECK-DAG:   lshr i32 %x, 8
; CHECK-DAG:   lshr i32 %x, 24
; CHECK-DAG:   and i32 {{.*}}, 16711680
; CHECK-DAG:   and i32 {{.*}}, 65280
; CHECK:       ret i32
  %r = call i32 @llvm.bswap.i32(i32 %x)
  ret i32 %r
}

; @llvm.fshl is expanded in place.
define i32 @fshl_i32(i32 %a, i32 %b, i32 %c) {
; CHECK-LABEL: define i32 @fshl_i32(
; CHECK:       %[[#AMT:]] = and i32 %c, 31
; CHECK:       %[[#B1:]]  = lshr i32 %b, 1
; CHECK:       %[[#SUB:]] = sub i32 31, %[[#AMT]]
; CHECK:       %[[#A:]]   = shl i32 %a, %[[#AMT]]
; CHECK:       %[[#B:]]   = lshr i32 %[[#B1]], %[[#SUB]]
; CHECK:       %[[R:.*]]  = or i32 %[[#A]], %[[#B]]
; CHECK:       ret i32 %[[R]]
  %r = call i32 @llvm.fshl.i32(i32 %a, i32 %b, i32 %c)
  ret i32 %r
}

; @llvm.fshr is expanded in place.
define i32 @fshr_i32(i32 %a, i32 %b, i32 %c) {
; CHECK-LABEL: define i32 @fshr_i32(
; CHECK:       %[[#AMT:]] = and i32 %c, 31
; CHECK:       %[[#A1:]]  = shl i32 %a, 1
; CHECK:       %[[#SUB:]] = sub i32 31, %[[#AMT]]
; CHECK:       %[[#A:]]   = shl i32 %[[#A1]], %[[#SUB]]
; CHECK:       %[[#B:]]   = lshr i32 %b, %[[#AMT]]
; CHECK:       %[[R:.*]]  = or i32 %[[#A]], %[[#B]]
; CHECK:       ret i32 %[[R]]
  %r = call i32 @llvm.fshr.i32(i32 %a, i32 %b, i32 %c)
  ret i32 %r
}

; Rotates use a form that InstCombine turns back into a funnel shift.
define i32 @rotl_i32(i32 %a, i32 %c) {
; CHECK-LABEL: define i32 @rotl_i32(
; CHECK:       %[[#AMT:]] = and i32 %c, 31
; CHECK:       %[[#NEG:]] = sub i32 0, %c
; CHECK:       %[[#INV:]] = and i32 %[[#NEG]], 31
; CHECK:       %[[#HI:]]  = shl i32 %a, %[[#AMT]]
; CHECK:       %[[#LO:]]  = lshr i32 %a, %[[#INV]]
; CHECK:       or i32 %[[#HI]], %[[#LO]]
  %r = call i32 @llvm.fshl.i32(i32 %a, i32 %a, i32 %c)
  ret i32 %r
}

; The bit width is not a power of two.
define i24 @rotr_i24(i24 %a, i24 %c) {
; CHECK-LABEL: define i24 @rotr_i24(
; CHECK:       %[[#AMT:]] = urem i24 %c, 24
; CHECK:       %[[#A1:]]  = shl i24 %a, 1
; CHECK:       %[[#SUB:]] = sub i24 23, %[[#AMT]]
; CHECK:       %[[#HI:]]  = shl i24 %[[#A1]], %[[#SUB]]
; CHECK:       %[[#LO:]]  = lshr i24 %a, %[[#AMT]]
; CHECK:       or i24 %[[#HI]], %[[#LO]]
  %r = call i24 @llvm.fshr.i24(i24 %a, i24 %a, i24 %c)
  ret i24 %r
}

; A shift amount that is zero modulo the bit width must not become poison.
define <2 x i32> @fshl_zero_amount(<2 x i32> %a) {
; CHECK-LABEL: define <2 x i32> @fshl_zero_amount(
; CHECK:       %[[#A:]]  = shl <2 x i32> %a, <i32 8, i32 0>
; CHECK:       %[[R:.*]] = or <2 x i32> %[[#A]], <i32 1, i32 0>
; CHECK:       ret <2 x i32> %[[R]]
  %r = call <2 x i32> @llvm.fshl.v2i32(<2 x i32> %a, <2 x i32> <i32 16777216, i32 7>, <2 x i32> <i32 8, i32 32>)
  ret <2 x i32> %r
}

define i32 @fshr_zero_amount() {
; CHECK-LABEL: define i32 @fshr_zero_amount(
; CHECK:       ret i32 7
  %r = call i32 @llvm.fshr.i32(i32 5, i32 7, i32 0)
  ret i32 %r
}

; Parameter attributes of the original intrinsic are propagated
; to the generated SPIR-V.
define void @memset_attrs(ptr %p, i8 %v, i32 %n) {
; CHECK-LABEL: define void @memset_attrs(
  call void @llvm.memset.p0.i32(ptr nocapture writeonly %p, i8 %v, i32 %n, i1 false)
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

; The memset helper definition carries the destination attributes propagated
; from the original @llvm.memset intrinsic.
; CHECK-LABEL: define void @spirv.llvm_memset_p0_i32(
; CHECK-SAME:    ptr writeonly {{.*}}captures(none) %dest,

declare void @llvm.memset.p0.i32(ptr nocapture writeonly, i8, i32, i1)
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
