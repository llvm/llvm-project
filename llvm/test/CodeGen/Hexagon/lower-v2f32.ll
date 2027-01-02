; Validate that the v2f32 operations are correctly lowered.
; RUN: llc -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio < %s | FileCheck %s
; RUN: llc -mtriple=hexagon -mcpu=hexagonv83 -mattr=-audio < %s | FileCheck %s \
; RUN: --check-prefix=NOAUDIO

; CHECK-LABEL: test_v2f32_add
; CHECK: vsfadd
; NOAUDIO-LABEL: test_v2f32_add
; NOAUDIO-NOT: vsfadd
define <2 x float> @test_v2f32_add(<2 x float> %a, <2 x float> %b) {
  %r = fadd <2 x float> %a, %b
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_sub
; CHECK: vsfsub
; NOAUDIO-LABEL: test_v2f32_sub
; NOAUDIO-NOT: vsfsub
define <2 x float> @test_v2f32_sub(<2 x float> %a, <2 x float> %b) {
  %r = fsub <2 x float> %a, %b
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_mul
; CHECK: vsfmpy
; NOAUDIO-LABEL: test_v2f32_mul
; NOAUDIO-NOT: vsfmpy
define <2 x float> @test_v2f32_mul(<2 x float> %a, <2 x float> %b) {
  %r = fmul <2 x float> %a, %b
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_fma
; CHECK: += vsfmpy
; NOAUDIO-LABEL: test_v2f32_fma
; NOAUDIO-NOT: += vsfmpy
define <2 x float> @test_v2f32_fma(<2 x float> %a, <2 x float> %b, <2 x float> %c) {
  %r = call <2 x float> @llvm.fma.v2f32(<2 x float> %a, <2 x float> %b, <2 x float> %c)
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_fms
; CHECK: -= vsfmpy
; NOAUDIO-LABEL: test_v2f32_fms
; NOAUDIO-NOT: -= vsfmpy
define <2 x float> @test_v2f32_fms(<2 x float> %a, <2 x float> %b, <2 x float> %c) {
  %neg = fneg <2 x float> %a
  %r = call <2 x float> @llvm.fma.v2f32(<2 x float> %neg, <2 x float> %b, <2 x float> %c)
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_fneg
; CHECK: togglebit
; CHECK: togglebit
define <2 x float> @test_v2f32_fneg(<2 x float> %a) {
  %r = fneg <2 x float> %a
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_fabs
; CHECK: extractu
; CHECK: extractu
define <2 x float> @test_v2f32_fabs(<2 x float> %a) {
  %r = call <2 x float> @llvm.fabs.v2f32(<2 x float> %a)
  ret <2 x float> %r
}

; Load/Store tests
; CHECK-LABEL: test_v2f32_load
; CHECK: memd
define <2 x float> @test_v2f32_load(ptr %p) {
  %r = load <2 x float>, ptr %p, align 8
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_store
; CHECK: memd
define void @test_v2f32_store(ptr %p, <2 x float> %v) {
  store <2 x float> %v, ptr %p, align 8
  ret void
}

; CHECK-LABEL: test_v2f32_load_offset
; CHECK: memd({{r[0-9]+}}+#
define <2 x float> @test_v2f32_load_offset(ptr %p) {
  %p1 = getelementptr <2 x float>, ptr %p, i32 1
  %r = load <2 x float>, ptr %p1, align 8
  ret <2 x float> %r
}

; CHECK-LABEL: test_v2f32_store_offset
; CHECK: memd({{r[0-9]+}}+#
define void @test_v2f32_store_offset(ptr %p, <2 x float> %v) {
  %p1 = getelementptr <2 x float>, ptr %p, i32 1
  store <2 x float> %v, ptr %p1, align 8
  ret void
}

; CHECK-LABEL: test_v2f32_load_store_postinc
; CHECK: = memd({{r[0-9]+}}++#8
; CHECK: memd({{r[0-9]+}}++#8){{.*}}=
define <2 x float> @test_v2f32_load_store_postinc(ptr nocapture readonly %x.base, ptr nocapture readonly %y.base) local_unnamed_addr {
entry:
  br label %for.body

for.body:
  %i.09 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %i.08 = phi i32 [ 0, %entry ], [ %inc_store, %for.body ]
  %acc.08 = phi <2 x float> [ zeroinitializer, %entry ], [ %add, %for.body ]
  %arrayidx = getelementptr float, ptr %x.base, i32 %i.09
  %arrayidx1 = getelementptr float, ptr %y.base, i32 %i.09
  %0 = load <2 x float>, ptr %arrayidx, align 8
  %add = fadd contract <2 x float> %acc.08, %0
  store <2 x float> %add , ptr %arrayidx1, align 8
  %inc = add nuw nsw i32 %i.09, 2
  %inc_store = add nuw nsw i32 %i.08, 2
  %exitcond = icmp eq i32 %inc, 1024
  br i1 %exitcond, label %for.end, label %for.body

for.end:
  ret <2 x float> %add
}

; A reduction of the two elements is a single scalar operation.
; CHECK-LABEL: test_v2f32_reduce_fadd
; CHECK: r0 = sfadd(r0,r1)
; CHECK-NEXT: jumpr r31
define float @test_v2f32_reduce_fadd(<2 x float> %a) {
  %r = call reassoc float @llvm.vector.reduce.fadd.v2f32(float -0.0, <2 x float> %a)
  ret float %r
}

; CHECK-LABEL: test_v2f32_reduce_fmul
; CHECK: r0 = sfmpy(r0,r1)
; CHECK-NEXT: jumpr r31
define float @test_v2f32_reduce_fmul(<2 x float> %a) {
  %r = call reassoc float @llvm.vector.reduce.fmul.v2f32(float 1.0, <2 x float> %a)
  ret float %r
}

declare <2 x float> @llvm.fma.v2f32(<2 x float>, <2 x float>, <2 x float>)
declare <2 x float> @llvm.fabs.v2f32(<2 x float>)
declare float @llvm.vector.reduce.fadd.v2f32(float, <2 x float>)
declare float @llvm.vector.reduce.fmul.v2f32(float, <2 x float>)
