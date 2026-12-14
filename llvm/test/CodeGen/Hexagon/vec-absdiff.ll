; RUN: llc -mtriple=hexagon -mattr=-hvx -O2 < %s | FileCheck %s
; RUN: llc -mtriple=hexagon -mcpu=hexagonv60 -mattr=-hvx -O2 < %s \
; RUN:   | FileCheck %s --check-prefix=V60
;
; Scalar-SIMD (non-HVX) vector absolute difference.  The generic DAGCombiner
; canonicalizes abs(sub a,b) into ABDS/ABDU; these are marked Legal for the
; scalar vector types in HexagonISelLowering, and the patterns select the
; vabsdiff* instructions.  Only signed byte/halfword/word and unsigned bytes
; have a real scalar-SIMD instruction (no vabsdiffuh / vabsdiffuw).  The byte
; forms only exist on V62 and later, so V60 must not select them.

; CHECK-LABEL: absdiffb:
; CHECK: r{{[0-9]+:[0-9]+}} = vabsdiffb(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
; V60-LABEL: absdiffb:
; V60-NOT: vabsdiff
; V60: jumpr r31
define <8 x i8> @absdiffb(<8 x i8> %a, <8 x i8> %b) {
  %c = icmp sgt <8 x i8> %a, %b
  %ab = sub <8 x i8> %a, %b
  %ba = sub <8 x i8> %b, %a
  %r = select <8 x i1> %c, <8 x i8> %ab, <8 x i8> %ba
  ret <8 x i8> %r
}

; CHECK-LABEL: absdiffub:
; CHECK: r{{[0-9]+:[0-9]+}} = vabsdiffub(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
; V60-LABEL: absdiffub:
; V60-NOT: vabsdiff
; V60: jumpr r31
define <8 x i8> @absdiffub(<8 x i8> %a, <8 x i8> %b) {
  %c = icmp ugt <8 x i8> %a, %b
  %ab = sub <8 x i8> %a, %b
  %ba = sub <8 x i8> %b, %a
  %r = select <8 x i1> %c, <8 x i8> %ab, <8 x i8> %ba
  ret <8 x i8> %r
}

; CHECK-LABEL: absdiffh:
; CHECK: r{{[0-9]+:[0-9]+}} = vabsdiffh(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
; V60-LABEL: absdiffh:
; V60: vabsdiffh(
define <4 x i16> @absdiffh(<4 x i16> %a, <4 x i16> %b) {
  %c = icmp sgt <4 x i16> %a, %b
  %ab = sub <4 x i16> %a, %b
  %ba = sub <4 x i16> %b, %a
  %r = select <4 x i1> %c, <4 x i16> %ab, <4 x i16> %ba
  ret <4 x i16> %r
}

; CHECK-LABEL: absdiffw:
; CHECK: r{{[0-9]+:[0-9]+}} = vabsdiffw(r{{[0-9]+:[0-9]+}},r{{[0-9]+:[0-9]+}})
; V60-LABEL: absdiffw:
; V60: vabsdiffw(
define <2 x i32> @absdiffw(<2 x i32> %a, <2 x i32> %b) {
  %c = icmp sgt <2 x i32> %a, %b
  %ab = sub <2 x i32> %a, %b
  %ba = sub <2 x i32> %b, %a
  %r = select <2 x i1> %c, <2 x i32> %ab, <2 x i32> %ba
  ret <2 x i32> %r
}
