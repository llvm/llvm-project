; RUN: llc -mtriple=hexagon < %s | FileCheck --enable-var-scope %s
;
; Test v4i1/v2i1/v8i1 predicate bit packing via ReplaceNodeResults.

target triple = "hexagon"

define i32 @bitcast_v4i1_lane2(ptr %p) {
; CHECK-LABEL: bitcast_v4i1_lane2:
; CHECK: r[[R:[0-9]+]] = memub(r0+#0)
; CHECK: r0 = extractu(r[[R]],#1,#2)
entry:
  %m = load <4 x i1>, ptr %p, align 1
  %b = bitcast <4 x i1> %m to i4
  %z = zext i4 %b to i32
  %a = and i32 %z, 4
  %c = icmp ne i32 %a, 0
  %r = zext i1 %c to i32
  ret i32 %r
}

define i32 @bitcast_v2i1_lane1(ptr %p) {
; CHECK-LABEL: bitcast_v2i1_lane1:
; CHECK: r[[R:[0-9]+]] = memub(r0+#0)
; CHECK: r0 = extractu(r[[R]],#7,#1)
entry:
  %m = load <2 x i1>, ptr %p, align 1
  %b = bitcast <2 x i1> %m to i2
  %z = zext i2 %b to i32
  %a = and i32 %z, 2
  %c = icmp ne i32 %a, 0
  %r = zext i1 %c to i32
  ret i32 %r
}

define i32 @bitcast_v8i1_lane5(ptr %p) {
; CHECK-LABEL: bitcast_v8i1_lane5:
; CHECK: r[[R:[0-9]+]] = memub(r0+#0)
; CHECK: r0 = extractu(r[[R]],#1,#5)
entry:
  %m = load <8 x i1>, ptr %p, align 1
  %b = bitcast <8 x i1> %m to i8
  %z = zext i8 %b to i32
  %a = and i32 %z, 32
  %c = icmp ne i32 %a, 0
  %r = zext i1 %c to i32
  ret i32 %r
}

define i32 @bitcast_v4i1_lane1_eq(ptr %p) {
; CHECK-LABEL: bitcast_v4i1_lane1_eq:
; CHECK: r[[R:[0-9]+]] = memub(r0+#0)
; CHECK: p0 = !tstbit(r[[R]],#1)
; CHECK: r0 = mux(p0,#1,#0)
entry:
  %m = load <4 x i1>, ptr %p, align 1
  %b = bitcast <4 x i1> %m to i4
  %z = zext i4 %b to i32
  %a = and i32 %z, 2
  %c = icmp eq i32 %a, 0
  %r = zext i1 %c to i32
  ret i32 %r
}

define i8 @bitcast_v4i1_all(<4 x i16> %a, <4 x i16> %b) {
; CHECK-LABEL: bitcast_v4i1_all:
; CHECK: [[PR:r[0-9]+]] = p0
; CHECK-DAG: [[REG1:r[0-9]+]] = and([[PR]],#1)
; CHECK-DAG: [[REG2:r[0-9]+]] = and([[PR]],#4)
; CHECK-DAG: [[REG3:r[0-9]+]] = and([[PR]],#16)
; CHECK-DAG: [[REG4:r[0-9]+]] = and([[PR]],#64)
; CHECK: r0 |= lsr([[REG2]],#1)
; CHECK: r0 |= lsr([[REG3]],#2)
; CHECK: r0 |= lsr([[REG4]],#3)
  %c = icmp eq <4 x i16> %a, %b
  %m = bitcast <4 x i1> %c to i4
  %r = zext i4 %m to i8
  ret i8 %r
}

define i8 @bitcast_v2i1_all(<2 x i32> %a, <2 x i32> %b) {
; CHECK-LABEL: bitcast_v2i1_all:
; CHECK: [[PR:r[0-9]+]] = p0
; CHECK-DAG: [[REG1:r[0-9]+]] = and([[PR]],#1)
; CHECK-DAG: [[REG2:r[0-9]+]] = and([[PR]],#16)
; CHECK: r0 |= lsr([[REG2]],#3)
  %c = icmp eq <2 x i32> %a, %b
  %m = bitcast <2 x i1> %c to i2
  %r = zext i2 %m to i8
  ret i8 %r
}
