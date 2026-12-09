; Test that SIMD vectorization is enabled on v83 without audio extension
; RUN: opt -passes=loop-vectorize -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio -S --enable-hexagon-scalar-vectorization < %s | FileCheck %s
; RUN: opt -passes=loop-vectorize -mtriple=hexagon -mcpu=hexagonv68 -mattr=+audio -S --enable-hexagon-scalar-vectorization < %s | FileCheck %s

; Test v2i16 vectorization with audio (should vectorize on both v68 and v83)
; CHECK-LABEL: @test_v2i16_add(
; CHECK: vector.body:
; CHECK: load <4 x i16>
; CHECK: add <4 x i16>
; CHECK: store <4 x i16>

define void @test_v2i16_add(ptr %a, ptr %b, ptr %c) {
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %arrayidx = getelementptr inbounds i16, ptr %a, i32 %i
  %0 = load i16, ptr %arrayidx, align 2
  %arrayidx1 = getelementptr inbounds i16, ptr %b, i32 %i
  %1 = load i16, ptr %arrayidx1, align 2
  %add = add i16 %1, %0
  %arrayidx2 = getelementptr inbounds i16, ptr %c, i32 %i
  store i16 %add, ptr %arrayidx2, align 2
  %inc = add nuw nsw i32 %i, 1
  %exitcond = icmp eq i32 %inc, 16
  br i1 %exitcond, label %for.end, label %for.body, !llvm.loop !0

for.end:
  ret void
}

; Test v4i8 vectorization on v83 (should vectorize)
; CHECK-LABEL: @test_v4i8_add(
; CHECK: vector.body:
; CHECK: load <8 x i8>
; CHECK: add <8 x i8>
; CHECK: store <8 x i8>

define void @test_v4i8_add(ptr %a, ptr %b, ptr %c) {
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %arrayidx = getelementptr inbounds i8, ptr %a, i32 %i
  %0 = load i8, ptr %arrayidx, align 1
  %arrayidx1 = getelementptr inbounds i8, ptr %b, i32 %i
  %1 = load i8, ptr %arrayidx1, align 1
  %add = add i8 %1, %0
  %arrayidx2 = getelementptr inbounds i8, ptr %c, i32 %i
  store i8 %add, ptr %arrayidx2, align 1
  %inc = add nuw nsw i32 %i, 1
  %exitcond = icmp eq i32 %inc, 32
  br i1 %exitcond, label %for.end, label %for.body, !llvm.loop !0

for.end:
  ret void
}

; Test v2i32 vectorization on v83 (should vectorize)
; CHECK-LABEL: @test_v2i32_add(
; CHECK: vector.body:
; CHECK: load <2 x i32>
; CHECK: add <2 x i32>
; CHECK: store <2 x i32>

define void @test_v2i32_add(ptr %a, ptr %b, ptr %c) {
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %arrayidx = getelementptr inbounds i32, ptr %a, i32 %i
  %0 = load i32, ptr %arrayidx, align 4
  %arrayidx1 = getelementptr inbounds i32, ptr %b, i32 %i
  %1 = load i32, ptr %arrayidx1, align 4
  %add = add i32 %1, %0
  %arrayidx2 = getelementptr inbounds i32, ptr %c, i32 %i
  store i32 %add, ptr %arrayidx2, align 4
  %inc = add nuw nsw i32 %i, 1
  %exitcond = icmp eq i32 %inc, 8
  br i1 %exitcond, label %for.end, label %for.body, !llvm.loop !0

for.end:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.vectorize.enable"}
