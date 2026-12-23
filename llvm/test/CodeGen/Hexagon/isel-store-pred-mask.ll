; RUN: llc -mtriple=hexagon < %s | FileCheck %s
;
; Test v4i1/v2i1/v8i1 predicate bit packing while storing.

target triple = "hexagon"

define void @store_v4i1(<4 x i16> %a, <4 x i16> %b, ptr %p) {
; CHECK-LABEL: store_v4i1:
; CHECK: p0 = vcmph.eq(r1:0,r3:2)
; CHECK: r1 = #0
; CHECK: r0 = p0
; CHECK: r1:0 = deinterleave(r1:0)
; CHECK: memb(r4+#0) = r0
entry:
  %cmp = icmp eq <4 x i16> %a, %b
  store <4 x i1> %cmp, ptr %p, align 1
  ret void
}

define void @store_v2i1(<2 x i32> %a, <2 x i32> %b, ptr %p) {
; CHECK-LABEL: store_v2i1:
; CHECK: p0 = vcmpw.eq(r1:0,r3:2)
; CHECK: r0 = p0
; CHECK: r2 = and(r0,#16)
; CHECK: r0 = and(r0,#1)
; CHECK: r0 |= lsr(r2,#3)
; CHECK: memb(r4+#0) = r0.new
entry:
  %cmp = icmp eq <2 x i32> %a, %b
  store <2 x i1> %cmp, ptr %p, align 1
  ret void
}
