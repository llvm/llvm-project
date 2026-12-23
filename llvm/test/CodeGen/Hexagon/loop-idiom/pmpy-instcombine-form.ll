; RUN: opt -p hexagon-loop-idiom -S < %s | FileCheck %s

; InstCombine canonicalizes "R' = c ? R : R ^ (Q << i)" into
; "R' = R ^ (c ? 0 : (Q << i))", which is what the pass sees in -O2.
; The xor feeding the PHI must still be recognized as a pmpy.

target triple = "hexagon"

; CHECK-LABEL: define i64 @fixed32(
; CHECK: call i64 @llvm.hexagon.M4.pmpyw(i32 %P, i32 %Q)
define i64 @fixed32(i32 %P, i32 %Q) {
entry:
  %conv = zext i32 %Q to i64
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl nuw i32 1, %i
  %and = and i32 %bit, %P
  %test = icmp eq i32 %and, 0
  %ie = zext nneg i32 %i to i64
  %shl = shl nuw nsw i64 %conv, %ie
  %term = select i1 %test, i64 0, i64 %shl
  %r.next = xor i64 %term, %r
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ne i32 %inc, 32
  br i1 %cont, label %for.body, label %exit

exit:
  ret i64 %r.next
}

; The xor is a pmpy step in shape, but it xors into %X, not the loop PHI.
; This used to hit assert(FoundScan). Not replaced.
; CHECK-LABEL: define i64 @xor_root(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: ret i64
define i64 @xor_root(i32 %P, i32 %Q, i64 %X) {
entry:
  %conv = zext i32 %Q to i64
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl nuw i32 1, %i
  %and = and i32 %bit, %P
  %test = icmp eq i32 %and, 0
  %ie = zext nneg i32 %i to i64
  %shl = shl nuw nsw i64 %conv, %ie
  %term = select i1 %test, i64 0, i64 %shl
  %r.next = xor i64 %term, %X
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ne i32 %inc, 32
  br i1 %cont, label %for.body, label %exit
exit:
  ret i64 %r.next
}

; Inverse pmpy (R tests its own bits) with a variable Q, as -O2 delivers it
; for "if (R & (1u << i)) R ^= Q << i". The inverse needs a constant Q; this
; used to assert in generate(). Not replaced.
; CHECK-LABEL: define i32 @inv_varq(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: ret i32
define i32 @inv_varq(i32 %P, i32 %Q) {
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i32 [ %P, %entry ], [ %r.next, %for.body ]
  %bit = shl nuw i32 1, %i
  %and = and i32 %bit, %r
  %test = icmp eq i32 %and, 0
  %shl = shl i32 %Q, %i
  %term = select i1 %test, i32 0, i32 %shl
  %r.next = xor i32 %term, %r
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ne i32 %inc, 32
  br i1 %cont, label %for.body, label %exit

exit:
  ret i32 %r.next
}

; R starts at %S, not 0: the result is S ^ P.Q. S used to be dropped.
; CHECK-LABEL: define i64 @start_s(
; CHECK: [[M:%.*]] = call i64 @llvm.hexagon.M4.pmpyw(i32 %P, i32 %Q)
; CHECK: xor i64 [[M]], %S
define i64 @start_s(i32 %P, i32 %Q, i64 %S) {
entry:
  %conv = zext i32 %Q to i64
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ %S, %entry ], [ %r.next, %for.body ]
  %bit = shl nuw i32 1, %i
  %and = and i32 %bit, %P
  %test = icmp eq i32 %and, 0
  %ie = zext nneg i32 %i to i64
  %shl = shl nuw nsw i64 %conv, %ie
  %term = select i1 %test, i64 0, i64 %shl
  %r.next = xor i64 %term, %r
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ne i32 %inc, 32
  br i1 %cont, label %for.body, label %exit

exit:
  ret i64 %r.next
}

; R and S are wider than the 64-bit pmpyw result: the high bits of S must be
; kept, so the xor is done in i128.
; CHECK-LABEL: define i128 @start128(
; CHECK: [[M:%.*]] = call i64 @llvm.hexagon.M4.pmpyw(i32 %P, i32 %Q)
; CHECK: [[Z:%.*]] = zext i64 [[M]] to i128
; CHECK: xor i128 [[Z]], %S
define i128 @start128(i32 %P, i32 %Q, i128 %S) {
entry:
  %conv = zext i32 %Q to i128
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i128 [ %S, %entry ], [ %r.next, %for.body ]
  %bit = shl nuw i32 1, %i
  %and = and i32 %bit, %P
  %test = icmp eq i32 %and, 0
  %ie = zext nneg i32 %i to i128
  %shl = shl nuw nsw i128 %conv, %ie
  %term = select i1 %test, i128 0, i128 %shl
  %r.next = xor i128 %term, %r
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ne i32 %inc, 32
  br i1 %cont, label %for.body, label %exit

exit:
  ret i128 %r.next
}

; Inverse pmpy with a constant Q: R = ((P/Q).Q) + P. The "+ P" used to be
; missing, so this returned P instead of 0.
; CHECK-LABEL: define i32 @inv_constq(
; CHECK: call i64 @llvm.hexagon.M4.pmpyw(
; CHECK: [[M:%.*]] = call i64 @llvm.hexagon.M4.pmpyw(
; CHECK: [[Z:%.*]] = zext i32 %P to i64
; CHECK: xor i64 [[M]], [[Z]]
define i32 @inv_constq(i32 %P) {
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i32 [ %P, %entry ], [ %r.next, %for.body ]
  %bit = shl nuw i32 1, %i
  %and = and i32 %bit, %r
  %test = icmp eq i32 %and, 0
  %shl = shl i32 29, %i
  %term = select i1 %test, i32 0, i32 %shl
  %r.next = xor i32 %term, %r
  %inc = add nuw nsw i32 %i, 1
  %cont = icmp ne i32 %inc, 32
  br i1 %cont, label %for.body, label %exit

exit:
  ret i32 %r.next
}

; pmpyw takes 32-bit operands. A narrower P and Q are zero-extended. A wider
; one, or an inverse pmpy that is not exactly 32 bits, leaves the loop alone.
; All three used to crash.

; CHECK-LABEL: define i64 @width16(
; CHECK-DAG: [[P:%.*]] = zext i16 %P to i32
; CHECK-DAG: [[Q:%.*]] = zext i16 %Q to i32
; CHECK: [[M:%.*]] = and i32 [[P]], 255
; CHECK: call i64 @llvm.hexagon.M4.pmpyw(i32 [[M]], i32 [[Q]])
define i64 @width16(i16 %P, i16 %Q) {
entry:
  br label %for.body

for.body:
  %i = phi i16 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl i16 1, %i
  %masked = and i16 %bit, %P
  %test = icmp eq i16 %masked, 0
  %ie = zext i16 %i to i64
  %q64 = zext i16 %Q to i64
  %qshift = shl i64 %q64, %ie
  %term = xor i64 %qshift, %r
  %r.next = select i1 %test, i64 %r, i64 %term
  %inc = add nuw nsw i16 %i, 1
  %cont = icmp ult i16 %inc, 8
  br i1 %cont, label %for.body, label %exit

exit:
  ret i64 %r.next
}

; CHECK-LABEL: define i64 @width64(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: ret i64
define i64 @width64(i64 %P, i32 %Q) {
entry:
  br label %for.body

for.body:
  %i = phi i64 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl i64 1, %i
  %masked = and i64 %bit, %P
  %test = icmp eq i64 %masked, 0
  %q64 = zext i32 %Q to i64
  %qshift = shl i64 %q64, %i
  %term = xor i64 %qshift, %r
  %r.next = select i1 %test, i64 %r, i64 %term
  %inc = add nuw nsw i64 %i, 1
  %cont = icmp ult i64 %inc, 8
  br i1 %cont, label %for.body, label %exit

exit:
  ret i64 %r.next
}

; Same in the InstCombine form: the pass gives up before rewriting the xor
; into a select, so the loop is left unchanged.
; CHECK-LABEL: define i64 @width64_xor(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: %term = select i1 %test, i64 0, i64 %shl
; CHECK-NEXT: %r.next = xor i64 %term, %r
define i64 @width64_xor(i64 %P, i64 %Q) {
entry:
  br label %for.body

for.body:
  %i = phi i64 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i64 [ 0, %entry ], [ %r.next, %for.body ]
  %bit = shl nuw i64 1, %i
  %and = and i64 %bit, %P
  %test = icmp eq i64 %and, 0
  %shl = shl i64 %Q, %i
  %term = select i1 %test, i64 0, i64 %shl
  %r.next = xor i64 %term, %r
  %inc = add nuw nsw i64 %i, 1
  %cont = icmp ne i64 %inc, 8
  br i1 %cont, label %for.body, label %exit

exit:
  ret i64 %r.next
}

; CHECK-LABEL: define i16 @inv16(
; CHECK-NOT: call i64 @llvm.hexagon.M4.pmpyw
; CHECK: ret i16
define i16 @inv16(i16 %P) {
entry:
  br label %for.body

for.body:
  %i = phi i16 [ 0, %entry ], [ %inc, %for.body ]
  %r = phi i16 [ %P, %entry ], [ %r.next, %for.body ]
  %bit = shl i16 1, %i
  %masked = and i16 %bit, %r
  %test = icmp eq i16 %masked, 0
  %qshift = shl i16 7, %i
  %term = xor i16 %qshift, %r
  %r.next = select i1 %test, i16 %r, i16 %term
  %inc = add nuw nsw i16 %i, 1
  %cont = icmp ult i16 %inc, 8
  br i1 %cont, label %for.body, label %exit

exit:
  ret i16 %r.next
}
