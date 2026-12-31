; RUN: opt < %s -passes=instcombine -S | FileCheck %s

declare i16 @llvm.bswap.i16(i16)
declare i32 @llvm.bswap.i32(i32)
declare <2 x i16> @llvm.bswap.v2i16(<2 x i16>)

; Positive 1: Original issue #251995 FFmpeg reproducer: (raw != 0) & (bswap(raw) <u 33) -> (bswap(raw) - 1) <u 32
define i1 @and_ne_zero_bswap_ult_i16(i16 %raw) {
; CHECK-LABEL: define i1 @and_ne_zero_bswap_ult_i16(i16 %raw) {
; CHECK-NEXT:    %planes = call i16 @llvm.bswap.i16(i16 %raw)
; CHECK-NEXT:    [[OFF:%.*]] = add i16 %planes, -1
; CHECK-NEXT:    [[OK:%.*]] = icmp ult i16 [[OFF]], 32
; CHECK-NEXT:    ret i1 [[OK]]
;
  %planes = call i16 @llvm.bswap.i16(i16 %raw)
  %nz = icmp ne i16 %raw, 0
  %small = icmp ult i16 %planes, 33
  %ok = and i1 %nz, %small
  ret i1 %ok
}

; Positive 2: Commuted operands: (bswap(raw) <u 33) & (raw != 0) -> (bswap(raw) - 1) <u 32
define i1 @and_bswap_ult_ne_zero_commuted_i16(i16 %raw) {
; CHECK-LABEL: define i1 @and_bswap_ult_ne_zero_commuted_i16(i16 %raw) {
; CHECK-NEXT:    %planes = call i16 @llvm.bswap.i16(i16 %raw)
; CHECK-NEXT:    [[OFF:%.*]] = add i16 %planes, -1
; CHECK-NEXT:    [[OK:%.*]] = icmp ult i16 [[OFF]], 32
; CHECK-NEXT:    ret i1 [[OK]]
;
  %planes = call i16 @llvm.bswap.i16(i16 %raw)
  %small = icmp ult i16 %planes, 33
  %nz = icmp ne i16 %raw, 0
  %ok = and i1 %small, %nz
  ret i1 %ok
}

; Positive 3: Dual OR (De Morgan): (raw == 0) | (bswap(raw) >=u 33) -> (bswap(raw) - 33) <u -32
define i1 @or_eq_zero_bswap_uge_i32(i32 %raw) {
; CHECK-LABEL: define i1 @or_eq_zero_bswap_uge_i32(i32 %raw) {
; CHECK-NEXT:    %swapped = call i32 @llvm.bswap.i32(i32 %raw)
; CHECK-NEXT:    [[OFF:%.*]] = add i32 %swapped, -33
; CHECK-NEXT:    [[BAD:%.*]] = icmp ult i32 [[OFF]], -32
; CHECK-NEXT:    ret i1 [[BAD]]
;
  %swapped = call i32 @llvm.bswap.i32(i32 %raw)
  %iszero = icmp eq i32 %raw, 0
  %large = icmp uge i32 %swapped, 33
  %bad = or i1 %iszero, %large
  ret i1 %bad
}

; Positive 4: Logical AND (select i1 %nz, i1 %small, i1 false) -- poison-safe because bswap(poison) == poison
define i1 @logical_and_ne_zero_bswap_ult_i16(i16 %raw) {
; CHECK-LABEL: define i1 @logical_and_ne_zero_bswap_ult_i16(i16 %raw) {
; CHECK-NEXT:    %planes = call i16 @llvm.bswap.i16(i16 %raw)
; CHECK-NEXT:    [[OFF:%.*]] = add i16 %planes, -1
; CHECK-NEXT:    [[OK:%.*]] = icmp ult i16 [[OFF]], 32
; CHECK-NEXT:    ret i1 [[OK]]
;
  %planes = call i16 @llvm.bswap.i16(i16 %raw)
  %nz = icmp ne i16 %raw, 0
  %small = icmp ult i16 %planes, 33
  %ok = select i1 %nz, i1 %small, i1 false
  ret i1 %ok
}

; Positive 5: Vector <2 x i16> support
define <2 x i1> @and_ne_zero_bswap_ult_vec(<2 x i16> %raw) {
; CHECK-LABEL: define <2 x i1> @and_ne_zero_bswap_ult_vec(<2 x i16> %raw) {
; CHECK-NEXT:    %planes = call <2 x i16> @llvm.bswap.v2i16(<2 x i16> %raw)
; CHECK-NEXT:    [[OFF:%.*]] = add <2 x i16> %planes, splat (i16 -1)
; CHECK-NEXT:    [[OK:%.*]] = icmp ult <2 x i16> [[OFF]], splat (i16 32)
; CHECK-NEXT:    ret <2 x i1> [[OK]]
;
  %planes = call <2 x i16> @llvm.bswap.v2i16(<2 x i16> %raw)
  %nz = icmp ne <2 x i16> %raw, zeroinitializer
  %small = icmp ult <2 x i16> %planes, splat (i16 33)
  %ok = and <2 x i1> %nz, %small
  ret <2 x i1> %ok
}

; Negative 1: Nonzero constant comparison (raw != 512, where bswap(512) = 2 < 33) -- MUST NOT substitute bswap(raw)
define i1 @and_ne_512_bswap_ult_neg(i16 %raw) {
; CHECK-LABEL: define i1 @and_ne_512_bswap_ult_neg(i16 %raw) {
; CHECK-NEXT:    %planes = call i16 @llvm.bswap.i16(i16 %raw)
; CHECK-NEXT:    %ne = icmp ne i16 %raw, 512
; CHECK-NEXT:    %small = icmp ult i16 %planes, 33
; CHECK-NEXT:    %ok = and i1 %ne, %small
; CHECK-NEXT:    ret i1 %ok
;
  %planes = call i16 @llvm.bswap.i16(i16 %raw)
  %ne = icmp ne i16 %raw, 512
  %small = icmp ult i16 %planes, 33
  %ok = and i1 %ne, %small
  ret i1 %ok
}
