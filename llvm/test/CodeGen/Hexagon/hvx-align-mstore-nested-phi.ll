; RUN: opt -S -mtriple=hexagon -mattr=+hvxv79,+hvx-length128b -hexagon-vc < %s | FileCheck %s

; Alignment of masked load/store pointers that are loop PHIs. The pointer is
; only as aligned as its least aligned base and every offset added to it,
; including offsets added by outer loops.

; The row start advances by a runtime %stride, so %p is not 128-aligned even
; though %base is and the inner step is 128.
; CHECK-LABEL: @nested_runtime_stride_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p,
define void @nested_runtime_stride_store(ptr %base, i32 %stride, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %outer
outer:
  %row = phi ptr [ %base, %entry ], [ %row.next, %outer.latch ]
  br label %inner
inner:
  %p = phi ptr [ %row, %outer ], [ %p.next, %inner ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  %p.next = getelementptr i8, ptr %p, i32 128
  %ic = load volatile i1, ptr %f
  br i1 %ic, label %inner, label %outer.latch
outer.latch:
  %row.next = getelementptr i8, ptr %row, i32 %stride
  %oc = load volatile i1, ptr %f
  br i1 %oc, label %outer, label %exit
exit:
  ret void
}

; Same for a masked load.
; CHECK-LABEL: @nested_runtime_stride_load(
; CHECK: call <32 x float> @llvm.masked.load.v32f32.p0(ptr align 4 %p,
define void @nested_runtime_stride_load(ptr %base, i32 %stride, ptr %dst, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %outer
outer:
  %row = phi ptr [ %base, %entry ], [ %row.next, %outer.latch ]
  br label %inner
inner:
  %p = phi ptr [ %row, %outer ], [ %p.next, %inner ]
  %v = call <32 x float> @llvm.masked.load.v32f32.p0(ptr align 4 %p, <32 x i1> %mask, <32 x float> poison)
  store volatile <32 x float> %v, ptr %dst, align 128
  %p.next = getelementptr i8, ptr %p, i32 128
  %ic = load volatile i1, ptr %f
  br i1 %ic, label %inner, label %outer.latch
outer.latch:
  %row.next = getelementptr i8, ptr %row, i32 %stride
  %oc = load volatile i1, ptr %f
  br i1 %oc, label %outer, label %exit
exit:
  ret void
}

; The runtime stride is a multiple of 128 (%n << 7), so %p is 128-aligned.
; CHECK-LABEL: @nested_scaled_stride_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 128 %p,
define void @nested_scaled_stride_store(ptr %base, i32 %n, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  %stride = shl i32 %n, 7
  br label %outer
outer:
  %row = phi ptr [ %base, %entry ], [ %row.next, %outer.latch ]
  br label %inner
inner:
  %p = phi ptr [ %row, %outer ], [ %p.next, %inner ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  %p.next = getelementptr i8, ptr %p, i32 128
  %ic = load volatile i1, ptr %f
  br i1 %ic, label %inner, label %outer.latch
outer.latch:
  %row.next = getelementptr i8, ptr %row, i32 %stride
  %oc = load volatile i1, ptr %f
  br i1 %oc, label %outer, label %exit
exit:
  ret void
}

; A step inside the loop goes through another PHI: +128 or +64, so %p is
; only 64-aligned.
; CHECK-LABEL: @inner_phi_steps_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 64 %p,
define void @inner_phi_steps_store(ptr %base, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %loop
loop:
  %p = phi ptr [ %base, %entry ], [ %q, %latch ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  %c = load volatile i1, ptr %f
  br i1 %c, label %a, label %b
a:
  %pa = getelementptr i8, ptr %p, i32 128
  br label %latch
b:
  %pb = getelementptr i8, ptr %p, i32 64
  br label %latch
latch:
  %q = phi ptr [ %pa, %a ], [ %pb, %b ]
  %lc = load volatile i1, ptr %f
  br i1 %lc, label %loop, label %exit
exit:
  ret void
}

; Two back edges stepping +128 and +256: %p stays 128-aligned.
; CHECK-LABEL: @two_latches_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 128 %p,
define void @two_latches_store(ptr align 128 %base, ptr %src, i32 %len, ptr %f) #0 {
entry:
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %loop
loop:
  %p = phi ptr [ %base, %entry ], [ %p.a, %la ], [ %p.b, %lb ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  %c = load volatile i1, ptr %f
  br i1 %c, label %la, label %lb
la:
  %p.a = getelementptr i8, ptr %p, i32 128
  %ca = load volatile i1, ptr %f
  br i1 %ca, label %loop, label %exit
lb:
  %p.b = getelementptr i8, ptr %p, i32 256
  %cb = load volatile i1, ptr %f
  br i1 %cb, label %loop, label %exit
exit:
  ret void
}

; %x is promised 128-aligned only on the path that stores, but it reaches %p
; on every iteration. Facts about %x must hold where it enters %p (the end of
; %latch), so nothing is known and the store keeps align 4.
; CHECK-LABEL: @base_fact_on_one_path_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p,
define void @base_fact_on_one_path_store(ptr %base, ptr %pp, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %loop
loop:
  %p = phi ptr [ %base, %entry ], [ %x, %latch ]
  %x = load volatile ptr, ptr %pp
  %c = load volatile i1, ptr %f
  br i1 %c, label %then, label %latch
then:
  call void @llvm.assume(i1 true) [ "align"(ptr %x, i32 128) ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  br label %latch
latch:
  %lc = load volatile i1, ptr %f
  br i1 %lc, label %loop, label %exit
exit:
  ret void
}

; The step %s is promised to be a multiple of 128 only on the path that
; stores, but it is added on every iteration. Facts about a step must hold
; where it is added, so nothing is known and the store keeps align 4.
; CHECK-LABEL: @step_fact_on_one_path_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p,
define void @step_fact_on_one_path_store(ptr %base, ptr %sp, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %loop
loop:
  %p = phi ptr [ %base, %entry ], [ %p.next, %latch ]
  %s = load volatile i32, ptr %sp
  %c = load volatile i1, ptr %f
  br i1 %c, label %then, label %latch
then:
  %lo = and i32 %s, 127
  %z = icmp eq i32 %lo, 0
  call void @llvm.assume(i1 %z)
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  br label %latch
latch:
  %p.next = getelementptr i8, ptr %p, i32 %s
  %lc = load volatile i1, ptr %f
  br i1 %lc, label %loop, label %exit
exit:
  ret void
}

; Two +64 steps each trip add up to 128, so %p stays 128-aligned.
; CHECK-LABEL: @two_steps_sum_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 128 %p,
define void @two_steps_sum_store(ptr %base, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %loop
loop:
  %p = phi ptr [ %base, %entry ], [ %p.next, %loop ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  %q = getelementptr i8, ptr %p, i32 64
  %p.next = getelementptr i8, ptr %q, i32 64
  %c = load volatile i1, ptr %f
  br i1 %c, label %loop, label %exit
exit:
  ret void
}

; +64 or +192 through an inner PHI, then +64: each trip adds 128 or 256.
; CHECK-LABEL: @steps_sum_through_phi_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 128 %p,
define void @steps_sum_through_phi_store(ptr %base, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  br label %loop
loop:
  %p = phi ptr [ %base, %entry ], [ %p.next, %latch ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  %c = load volatile i1, ptr %f
  br i1 %c, label %a, label %b
a:
  %pa = getelementptr i8, ptr %p, i32 64
  br label %latch
b:
  %pb = getelementptr i8, ptr %p, i32 192
  br label %latch
latch:
  %q = phi ptr [ %pa, %a ], [ %pb, %b ]
  %p.next = getelementptr i8, ptr %q, i32 64
  %lc = load volatile i1, ptr %f
  br i1 %lc, label %loop, label %exit
exit:
  ret void
}

; The loop starts at %base + 64 and steps by 128 or 256: only 64-aligned.
; CHECK-LABEL: @offset_base_store(
; CHECK: call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 64 %p,
define void @offset_base_store(ptr %base, ptr %src, i32 %len, ptr %f) #0 {
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr %base, i32 128) ]
  %value = load <32 x float>, ptr %src, align 4
  %mask = call <32 x i1> @llvm.get.active.lane.mask.v32i1.i32(i32 0, i32 %len)
  %start = getelementptr i8, ptr %base, i32 64
  br label %loop
loop:
  %p = phi ptr [ %start, %entry ], [ %p.next, %loop ], [ %p.next2, %loop2 ]
  call void @llvm.masked.store.v32f32.p0(<32 x float> %value, ptr align 4 %p, <32 x i1> %mask)
  %p.next = getelementptr i8, ptr %p, i32 128
  %c = load volatile i1, ptr %f
  br i1 %c, label %loop, label %loop2
loop2:
  %p.next2 = getelementptr i8, ptr %p, i32 256
  %c2 = load volatile i1, ptr %f
  br i1 %c2, label %loop, label %exit
exit:
  ret void
}

attributes #0 = { "target-cpu"="hexagonv79" "target-features"="+hvxv79,+hvx-length128b" }
