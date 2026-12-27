; RUN: opt -S -passes=instcombine < %s | FileCheck %s
; RUN: opt -S -passes="function(instcombine),always-inline,function(sroa,instcombine)" < %s | FileCheck %s --check-prefix=WITNESS

target datalayout = "e-p:64:64-pe1:64:64-pu2:64:64-p3:32:32"

; The pointer load becomes poison if any bit is poison. Forwarding it to
; the byte load would also poison the defined low lane.
define internal i32 @partial_poison_forwarding(ptr %p, ptr %q) alwaysinline {
; CHECK-LABEL: @partial_poison_forwarding(
; CHECK:       [[P:%.*]] = load ptr, ptr %p
; CHECK-NEXT:  [[V:%.*]] = load <2 x i32>, ptr %p
; CHECK-NEXT:  store ptr [[P]], ptr %q
; CHECK-NEXT:  [[R:%.*]] = extractelement <2 x i32> [[V]], i64 0
; CHECK-NEXT:  ret i32 [[R]]
  %a = load ptr, ptr %p, align 8
  %b = load b64, ptr %p, align 8
  store ptr %a, ptr %q, align 8
  %lanes = bitcast b64 %b to <2 x b32>
  %lo = extractelement <2 x b32> %lanes, i32 0
  %r = bitcast b32 %lo to i32
  ret i32 %r
}

; Run InstCombine on the callee before inlining so the load-CSE path is
; exercised with unknown memory. The low lane must remain 42 after inlining.
define i32 @partial_poison() {
; WITNESS-LABEL: @partial_poison(
; WITNESS: ret i32 42
  %p = alloca i64, align 8
  %q = alloca ptr, align 8
  store b64 poison, ptr %p, align 8
  store i32 42, ptr %p, align 4
  %r = call i32 @partial_poison_forwarding(ptr %p, ptr %q)
  ret i32 %r
}

define ptr addrspace(3) @byte_to_32bit_ptr(ptr %p, ptr %q) {
; CHECK-LABEL: @byte_to_32bit_ptr(
; CHECK:       [[B:%.*]] = load b32, ptr %p
; CHECK-NEXT:  [[P:%.*]] = bitcast b32 [[B]] to ptr addrspace(3)
; CHECK-NEXT:  store b32 [[B]], ptr %q
; CHECK-NEXT:  ret ptr addrspace(3) [[P]]
  %b = load b32, ptr %p, align 4
  %v = load ptr addrspace(3), ptr %p, align 4
  store b32 %b, ptr %q, align 4
  ret ptr addrspace(3) %v
}

define ptr addrspace(1) @external_state(ptr %p, ptr %q) {
; CHECK-LABEL: @external_state(
; CHECK:       [[B:%.*]] = load b64, ptr %p
; CHECK-NEXT:  [[P:%.*]] = load ptr addrspace(1), ptr %p
; CHECK-NEXT:  store b64 [[B]], ptr %q
; CHECK-NEXT:  ret ptr addrspace(1) [[P]]
  %b = load b64, ptr %p, align 8
  %v = load ptr addrspace(1), ptr %p, align 8
  store b64 %b, ptr %q, align 8
  ret ptr addrspace(1) %v
}

define ptr addrspace(2) @unstable(ptr %p, ptr %q) {
; CHECK-LABEL: @unstable(
; CHECK:       [[B:%.*]] = load b64, ptr %p
; CHECK-NEXT:  [[P:%.*]] = load ptr addrspace(2), ptr %p
; CHECK-NEXT:  store b64 [[B]], ptr %q
; CHECK-NEXT:  ret ptr addrspace(2) [[P]]
  %b = load b64, ptr %p, align 8
  %v = load ptr addrspace(2), ptr %p, align 8
  store b64 %b, ptr %q, align 8
  ret ptr addrspace(2) %v
}

define ptr @group_source(ptr %p, ptr %q) {
; CHECK-LABEL: @group_source(
; CHECK:       [[B:%.*]] = load b64, ptr %p, align 8, !invariant.group
; CHECK-NEXT:  [[P:%.*]] = load ptr, ptr %p
; CHECK-NEXT:  store b64 [[B]], ptr %q
; CHECK-NEXT:  ret ptr [[P]]
  %b = load b64, ptr %p, align 8, !invariant.group !0
  %v = load ptr, ptr %p, align 8
  store b64 %b, ptr %q, align 8
  ret ptr %v
}

define ptr @group_target(ptr %p, ptr %q) {
; CHECK-LABEL: @group_target(
; CHECK:       [[B:%.*]] = load b64, ptr %p
; CHECK-NEXT:  [[P:%.*]] = load ptr, ptr %p, align 8, !invariant.group
; CHECK-NEXT:  store b64 [[B]], ptr %q
; CHECK-NEXT:  ret ptr [[P]]
  %b = load b64, ptr %p, align 8
  %v = load ptr, ptr %p, align 8, !invariant.group !0
  store b64 %b, ptr %q, align 8
  ret ptr %v
}

define <4 x i32> @elementwise_to_whole(ptr %p, ptr %q) {
; CHECK-LABEL: @elementwise_to_whole(
; CHECK:       [[A:%.*]] = load atomic elementwise <4 x i32>, ptr %p unordered, align 16
; CHECK-NEXT:  [[B:%.*]] = load atomic <4 x i32>, ptr %p unordered, align 16
; CHECK-NEXT:  store <4 x i32> [[A]], ptr %q
; CHECK-NEXT:  ret <4 x i32> [[B]]
  %a = load atomic elementwise <4 x i32>, ptr %p unordered, align 16
  %b = load atomic <4 x i32>, ptr %p unordered, align 16
  store <4 x i32> %a, ptr %q, align 16
  ret <4 x i32> %b
}

define ptr @different_width(ptr %p, ptr %q) {
; CHECK-LABEL: @different_width(
; CHECK:       [[B:%.*]] = load b32, ptr %p
; CHECK-NEXT:  [[P:%.*]] = load ptr, ptr %p
; CHECK-NEXT:  store b32 [[B]], ptr %q
; CHECK-NEXT:  ret ptr [[P]]
  %b = load b32, ptr %p, align 4
  %v = load ptr, ptr %p, align 8
  store b32 %b, ptr %q, align 4
  ret ptr %v
}

define ptr @volatile_target(ptr %p, ptr %q) {
; CHECK-LABEL: @volatile_target(
; CHECK:       [[B:%.*]] = load b64, ptr %p
; CHECK-NEXT:  [[P:%.*]] = load volatile ptr, ptr %p
; CHECK-NEXT:  store b64 [[B]], ptr %q
; CHECK-NEXT:  ret ptr [[P]]
  %b = load b64, ptr %p, align 8
  %v = load volatile ptr, ptr %p, align 8
  store b64 %b, ptr %q, align 8
  ret ptr %v
}

define ptr @ordered_target(ptr %p, ptr %q) {
; CHECK-LABEL: @ordered_target(
; CHECK:       [[B:%.*]] = load b64, ptr %p
; CHECK-NEXT:  [[P:%.*]] = load atomic ptr, ptr %p acquire, align 8
; CHECK-NEXT:  store b64 [[B]], ptr %q
; CHECK-NEXT:  ret ptr [[P]]
  %b = load b64, ptr %p, align 8
  %v = load atomic ptr, ptr %p acquire, align 8
  store b64 %b, ptr %q, align 8
  ret ptr %v
}

define ptr @pointer_metadata(ptr %p, ptr %q) {
; CHECK-LABEL: @pointer_metadata(
; CHECK:       [[B:%.*]] = load b64, ptr %p
; CHECK-NEXT:  [[P:%.*]] = bitcast b64 [[B]] to ptr
; CHECK-NEXT:  store b64 [[B]], ptr %q
; CHECK-NEXT:  ret ptr [[P]]
  %b = load b64, ptr %p, align 8
  %v = load ptr, ptr %p, align 8, !nonnull !0, !align !1, !noundef !0
  store b64 %b, ptr %q, align 8
  ret ptr %v
}

; Numeric conversions preserve poison when the lane boundaries match.
define i32 @float_to_int(ptr %p, ptr %q) {
; CHECK-LABEL: @float_to_int(
; CHECK:       [[F:%.*]] = load float, ptr %p
; CHECK-NEXT:  [[I:%.*]] = bitcast float [[F]] to i32
; CHECK-NEXT:  store float [[F]], ptr %q
; CHECK-NEXT:  ret i32 [[I]]
  %f = load float, ptr %p, align 4
  %i = load i32, ptr %p, align 4
  store float %f, ptr %q, align 4
  ret i32 %i
}

; Regrouping lanes can spread poison to a previously defined lane.
define <4 x i16> @regroup_lanes(ptr %p, ptr %q) {
; CHECK-LABEL: @regroup_lanes(
; CHECK:       [[A:%.*]] = load <2 x i32>, ptr %p
; CHECK-NEXT:  [[B:%.*]] = load <4 x i16>, ptr %p
; CHECK-NEXT:  store <2 x i32> [[A]], ptr %q
; CHECK-NEXT:  ret <4 x i16> [[B]]
  %a = load <2 x i32>, ptr %p, align 8
  %b = load <4 x i16>, ptr %p, align 8
  store <2 x i32> %a, ptr %q, align 8
  ret <4 x i16> %b
}

; The same FP-class mask can mean different bits in half and bfloat.
define bfloat @different_fp_formats(ptr %p, ptr %q) {
; CHECK-LABEL: @different_fp_formats(
; CHECK:       [[A:%.*]] = load half, ptr %p, align 2, !nofpclass
; CHECK-NEXT:  [[B:%.*]] = load bfloat, ptr %p, align 2, !nofpclass
; CHECK-NEXT:  store half [[A]], ptr %q
; CHECK-NEXT:  ret bfloat [[B]]
  %a = load half, ptr %p, align 2, !nofpclass !2
  %b = load bfloat, ptr %p, align 2, !nofpclass !2
  store half %a, ptr %q, align 2
  ret bfloat %b
}

!0 = !{}
!1 = !{i64 8}
!2 = !{i32 3}
