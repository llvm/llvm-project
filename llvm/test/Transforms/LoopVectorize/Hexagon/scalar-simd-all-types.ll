; RUN: opt -mtriple=hexagon -passes=loop-vectorize -S --enable-hexagon-scalar-vectorization < %s | FileCheck %s --check-prefix=INT
; RUN: opt -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio -passes=loop-vectorize -S --enable-hexagon-scalar-vectorization < %s | FileCheck %s

; Comprehensive test for all Hexagon scalar SIMD types:
; - Integer types: v4i8, v2i16, v8i8, v4i16, v2i32 (requires audio extension)
; - Float types: v2f32 (requires audio extension)

target datalayout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048"

; ===== Integer Tests (vectorize with audio) =====

; CHECK-LABEL: @test_i8_add(
; CHECK: vector.body:
; CHECK: load <{{[0-9]+}} x i8>
; CHECK: add <{{[0-9]+}} x i8>
define void @test_i8_add(ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %for.body ]
  %pa = getelementptr inbounds i8, ptr %a, i32 %i
  %pb = getelementptr inbounds i8, ptr %b, i32 %i
  %pc = getelementptr inbounds i8, ptr %c, i32 %i
  %va = load i8, ptr %pa, align 1
  %vb = load i8, ptr %pb, align 1
  %sum = add i8 %va, %vb
  store i8 %sum, ptr %pc, align 1
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %i.next, 64
  br i1 %cond, label %exit, label %for.body
exit:
  ret void
}

; INT-LABEL: @test_i16_add
; CHECK-LABEL: @test_i16_add(
; CHECK: vector.body:
; CHECK: load <{{[0-9]+}} x i16>
; CHECK: add <{{[0-9]+}} x i16>
define void @test_i16_add(ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %for.body ]
  %pa = getelementptr inbounds i16, ptr %a, i32 %i
  %pb = getelementptr inbounds i16, ptr %b, i32 %i
  %pc = getelementptr inbounds i16, ptr %c, i32 %i
  %va = load i16, ptr %pa, align 2
  %vb = load i16, ptr %pb, align 2
  %sum = add i16 %va, %vb
  store i16 %sum, ptr %pc, align 2
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %i.next, 32
  br i1 %cond, label %exit, label %for.body
exit:
  ret void
}

; INT-LABEL: @test_i32_add
; CHECK-LABEL: @test_i32_add(
; CHECK: vector.body:
; CHECK: load <{{[0-9]+}} x i32>
; CHECK: add <{{[0-9]+}} x i32>
define void @test_i32_add(ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %for.body ]
  %pa = getelementptr inbounds i32, ptr %a, i32 %i
  %pb = getelementptr inbounds i32, ptr %b, i32 %i
  %pc = getelementptr inbounds i32, ptr %c, i32 %i
  %va = load i32, ptr %pa, align 4
  %vb = load i32, ptr %pb, align 4
  %sum = add i32 %va, %vb
  store i32 %sum, ptr %pc, align 4
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %i.next, 16
  br i1 %cond, label %exit, label %for.body
exit:
  ret void
}

; INT-LABEL: @test_i16_mul
; CHECK-LABEL: @test_i16_mul(
; CHECK: vector.body:
; CHECK: load <{{[0-9]+}} x i16>
; CHECK: mul <{{[0-9]+}} x i16>
define void @test_i16_mul(ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %for.body ]
  %pa = getelementptr inbounds i16, ptr %a, i32 %i
  %pb = getelementptr inbounds i16, ptr %b, i32 %i
  %pc = getelementptr inbounds i16, ptr %c, i32 %i
  %va = load i16, ptr %pa, align 2
  %vb = load i16, ptr %pb, align 2
  %prod = mul i16 %va, %vb
  store i16 %prod, ptr %pc, align 2
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %i.next, 32
  br i1 %cond, label %exit, label %for.body
exit:
  ret void
}

; ===== Float Tests (require audio extension) =====
; v2f32 is not a legal type yet, so these loops stay scalar.

; AUDIO-LABEL: @test_float_add
; CHECK-LABEL: @test_float_add(
; CHECK-NOT: <2 x float>
; CHECK: fadd float
; CHECK-NOT: <2 x float>
define void @test_float_add(ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %for.body ]
  %pa = getelementptr inbounds float, ptr %a, i32 %i
  %pb = getelementptr inbounds float, ptr %b, i32 %i
  %pc = getelementptr inbounds float, ptr %c, i32 %i
  %va = load float, ptr %pa, align 4
  %vb = load float, ptr %pb, align 4
  %sum = fadd float %va, %vb
  store float %sum, ptr %pc, align 4
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %i.next, 16
  br i1 %cond, label %exit, label %for.body
exit:
  ret void
}

; AUDIO-LABEL: @test_float_sub
; CHECK-LABEL: @test_float_sub(
; CHECK-NOT: <2 x float>
; CHECK: fsub float
; CHECK-NOT: <2 x float>
define void @test_float_sub(ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %for.body ]
  %pa = getelementptr inbounds float, ptr %a, i32 %i
  %pb = getelementptr inbounds float, ptr %b, i32 %i
  %pc = getelementptr inbounds float, ptr %c, i32 %i
  %va = load float, ptr %pa, align 4
  %vb = load float, ptr %pb, align 4
  %diff = fsub float %va, %vb
  store float %diff, ptr %pc, align 4
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %i.next, 16
  br i1 %cond, label %exit, label %for.body
exit:
  ret void
}

; AUDIO-LABEL: @test_float_mul
; CHECK-LABEL: @test_float_mul(
; CHECK-NOT: <2 x float>
; CHECK: fmul float
; CHECK-NOT: <2 x float>
define void @test_float_mul(ptr noalias %a, ptr noalias %b, ptr noalias %c) {
entry:
  br label %for.body
for.body:
  %i = phi i32 [ 0, %entry ], [ %i.next, %for.body ]
  %pa = getelementptr inbounds float, ptr %a, i32 %i
  %pb = getelementptr inbounds float, ptr %b, i32 %i
  %pc = getelementptr inbounds float, ptr %c, i32 %i
  %va = load float, ptr %pa, align 4
  %vb = load float, ptr %pb, align 4
  %prod = fmul float %va, %vb
  store float %prod, ptr %pc, align 4
  %i.next = add nuw nsw i32 %i, 1
  %cond = icmp eq i32 %i.next, 16
  br i1 %cond, label %exit, label %for.body
exit:
  ret void
}
