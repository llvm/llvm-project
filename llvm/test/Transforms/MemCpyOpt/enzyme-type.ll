; RUN: opt < %s -passes=memcpyopt -S -verify-memoryssa | FileCheck %s

%struct.Pair = type { double, i64 }
@zero_global = internal constant [16 x i8] zeroinitializer, align 8

declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)
declare void @llvm.memmove.p0.p0.i64(ptr writeonly, ptr readonly, i64, i1 immarg)
declare void @llvm.memset.p0.i64(ptr writeonly, i8, i64, i1 immarg)
declare void @llvm.experimental.memset.pattern.p0.f64.i64(ptr writeonly, double, i64, i1 immarg)

; Merging consecutive stores of uniform type into a memset.
define void @merge_stores_uniform_truetype(ptr %p) {
; CHECK-LABEL: @merge_stores_uniform_truetype(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 32, i1 false), !enzyme_truetype [[DOUBLE:![0-9]+]]
  store double 0.0, ptr %p, align 8, !enzyme_truetype !0
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  store double 0.0, ptr %p1, align 8, !enzyme_truetype !0
  %p2 = getelementptr inbounds double, ptr %p, i64 2
  store double 0.0, ptr %p2, align 8, !enzyme_truetype !0
  %p3 = getelementptr inbounds double, ptr %p, i64 3
  store double 0.0, ptr %p3, align 8, !enzyme_truetype !0
  ret void
}

; Merging out-of-order stores of mixed types builds the combined layout.
define void @merge_stores_mixed_out_of_order(ptr %p) {
; CHECK-LABEL: @merge_stores_mixed_out_of_order(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 32, i1 false), !enzyme_truetype [[MIXED32:![0-9]+]]
  %p2 = getelementptr inbounds i8, ptr %p, i64 16
  store double 0.0, ptr %p2, align 8, !enzyme_truetype !0
  store double 0.0, ptr %p, align 8, !enzyme_truetype !0
  %p3 = getelementptr inbounds i8, ptr %p, i64 24
  store i64 0, ptr %p3, align 8, !enzyme_truetype !1
  %p1 = getelementptr inbounds i8, ptr %p, i64 8
  store i64 0, ptr %p1, align 8, !enzyme_truetype !1
  ret void
}

; If any merged store lacks an annotation, the combined memset drops it.
define void @merge_stores_partial_dropped(ptr %p) {
; CHECK-LABEL: @merge_stores_partial_dropped(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 32, i1 false){{$}}
  store double 0.0, ptr %p, align 8, !enzyme_truetype !0
  %p1 = getelementptr inbounds i8, ptr %p, i64 8
  store i64 0, ptr %p1, align 8
  %p2 = getelementptr inbounds i8, ptr %p, i64 16
  store double 0.0, ptr %p2, align 8, !enzyme_truetype !0
  %p3 = getelementptr inbounds i8, ptr %p, i64 24
  store i64 0, ptr %p3, align 8, !enzyme_truetype !1
  ret void
}

; Overlapping stores with conflicting annotations drop the annotation.
define void @merge_stores_overlap_conflict(ptr %p) {
; CHECK-LABEL: @merge_stores_overlap_conflict(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 16, i1 false){{$}}
  store double 0.0, ptr %p, align 8, !enzyme_truetype !0
  %p1 = getelementptr inbounds i8, ptr %p, i64 4
  store i64 0, ptr %p1, align 4, !enzyme_truetype !1
  %p2 = getelementptr inbounds i8, ptr %p, i64 8
  store double 0.0, ptr %p2, align 8, !enzyme_truetype !0
  ret void
}

; Merging two adjacent mixed-type memsets concatenates their layouts.
define void @merge_memsets_mixed(ptr %p) {
; CHECK-LABEL: @merge_memsets_mixed(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 32, i1 false), !enzyme_truetype [[MIXED32]]
  call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 16, i1 false), !enzyme_truetype !2
  %p1 = getelementptr inbounds i8, ptr %p, i64 16
  call void @llvm.memset.p0.i64(ptr align 8 %p1, i8 0, i64 16, i1 false), !enzyme_truetype !2
  ret void
}

; Merging two adjacent memset.pattern calls preserves !enzyme_truetype.
define void @merge_memset_pattern_truetype(ptr %p) {
; CHECK-LABEL: @merge_memset_pattern_truetype(
; CHECK: call void @llvm.experimental.memset.pattern.p0.f64.i64(ptr align 8 %p, double 1.500000e+00, i64 4, i1 false), !enzyme_truetype [[DOUBLE]]
  call void @llvm.experimental.memset.pattern.p0.f64.i64(ptr align 8 %p, double 1.5, i64 2, i1 false), !enzyme_truetype !0
  %p1 = getelementptr inbounds double, ptr %p, i64 2
  call void @llvm.experimental.memset.pattern.p0.f64.i64(ptr align 8 %p1, double 1.5, i64 2, i1 false), !enzyme_truetype !0
  ret void
}

; Aggregate zero store -> memset preserves !enzyme_truetype.
define void @aggregate_zero_store_truetype(ptr %p) {
; CHECK-LABEL: @aggregate_zero_store_truetype(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 16, i1 false), !enzyme_truetype [[MIXED16:![0-9]+]]
  store %struct.Pair zeroinitializer, ptr %p, align 8, !enzyme_truetype !2
  ret void
}

; Aggregate zero store -> memset converts !enzyme_stored_type.
define void @aggregate_zero_store_stored_type(ptr %p) {
; CHECK-LABEL: @aggregate_zero_store_stored_type(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %p, i8 0, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
  store %struct.Pair zeroinitializer, ptr %p, align 8, !enzyme_stored_type !3
  ret void
}

; Aggregate load+store -> memcpy propagates load's !enzyme_type.
define void @aggregate_load_store_to_memcpy_load_only(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @aggregate_load_store_to_memcpy_load_only(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
  %v = load %struct.Pair, ptr %src, align 8, !enzyme_type !3
  store %struct.Pair %v, ptr %dst, align 8
  ret void
}

; Aggregate load+store with conflicting types drops the annotation.
define void @aggregate_load_store_to_memcpy_conflict(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @aggregate_load_store_to_memcpy_conflict(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 16, i1 false){{$}}
  %v = load %struct.Pair, ptr %src, align 8, !enzyme_truetype !0
  store %struct.Pair %v, ptr %dst, align 8, !enzyme_truetype !1
  ret void
}

; memcpy from constant zero global -> memset preserves !enzyme_truetype.
define void @memcpy_from_const_global_truetype(ptr noalias %dst) {
; CHECK-LABEL: @memcpy_from_const_global_truetype(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 @zero_global, i64 16, i1 false), !enzyme_truetype !2
  ret void
}

; memcpy -> memcpy forwarding shifts MDep's !enzyme_truetype when M has none.
define void @memcpy_memcpy_forward_shift(ptr noalias %src, ptr noalias %mid, ptr noalias %dst) {
; CHECK-LABEL: @memcpy_memcpy_forward_shift(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %mid, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %{{.*}}, i64 8, i1 false), !enzyme_truetype [[INT:![0-9]+]]
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %mid, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype !2
  %mid_hi = getelementptr inbounds i8, ptr %mid, i64 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %mid_hi, i64 8, i1 false)
  ret void
}

; memcpy -> memcpy forwarding clips MDep before checking agreement with M.
define void @memcpy_memcpy_forward_clip_agree(ptr noalias %src, ptr noalias %mid, ptr noalias %dst) {
; CHECK-LABEL: @memcpy_memcpy_forward_clip_agree(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %mid, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 8, i1 false), !enzyme_truetype [[DOUBLE]]
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %mid, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype !2
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %mid, i64 8, i1 false), !enzyme_truetype !0
  ret void
}

; memcpy -> memcpy forwarding with conflicting types drops the annotation.
define void @memcpy_memcpy_forward_conflict(ptr noalias %src, ptr noalias %mid, ptr noalias %dst) {
; CHECK-LABEL: @memcpy_memcpy_forward_conflict(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %mid, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 8, i1 false){{$}}
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %mid, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype !2
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %mid, i64 8, i1 false), !enzyme_truetype !1
  ret void
}

; memset + memcpy -> tail memset shifts !enzyme_truetype.
define void @memset_memcpy_tail_shift(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @memset_memcpy_tail_shift(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %{{.*}}, i8 0, i64 8, i1 false), !enzyme_truetype [[INT]]
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 8, i1 false)
  call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 16, i1 false), !enzyme_truetype !2
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 8, i1 false)
  ret void
}

; memset + memcpy with variable sizes keeps uniform !enzyme_truetype.
define void @memset_memcpy_tail_var_size_uniform(ptr noalias %dst, ptr noalias %src, i64 %n, i64 %k) {
; CHECK-LABEL: @memset_memcpy_tail_var_size_uniform(
; CHECK: call void @llvm.memset.p0.i64(ptr align 1 %{{.*}}, i8 0, i64 %{{.*}}, i1 false), !enzyme_truetype [[DOUBLE]]
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 %k_nz, i1 false)
  %k_nz = or i64 %k, 1
  call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 %n, i1 false), !enzyme_truetype !0
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 %k_nz, i1 false)
  ret void
}

; memset + memcpy -> memset + memset propagates source memset's !enzyme_truetype.
define void @memcpy_to_memset_from_src(ptr noalias %dst1, ptr noalias %dst2) {
; CHECK-LABEL: @memcpy_to_memset_from_src(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst1, i8 0, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst2, i8 0, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
  call void @llvm.memset.p0.i64(ptr align 8 %dst1, i8 0, i64 16, i1 false), !enzyme_truetype !2
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst2, ptr align 8 %dst1, i64 16, i1 false)
  ret void
}

; memset + offset memcpy -> memset shifts source memset's !enzyme_truetype.
define void @memcpy_to_memset_offset_from_src(ptr noalias %dst1, ptr noalias %dst2) {
; CHECK-LABEL: @memcpy_to_memset_offset_from_src(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst1, i8 0, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst2, i8 0, i64 8, i1 false), !enzyme_truetype [[INT]]
  call void @llvm.memset.p0.i64(ptr align 8 %dst1, i8 0, i64 16, i1 false), !enzyme_truetype !2
  %src = getelementptr inbounds i8, ptr %dst1, i64 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst2, ptr align 8 %src, i64 8, i1 false)
  ret void
}

; Negative-offset memcpy-to-memset shifts the memcpy's !enzyme_truetype.
define void @memcpy_to_memset_neg_offset(ptr noalias %dst) {
; CHECK-LABEL: @memcpy_to_memset_neg_offset(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %tmp_hi, i8 0, i64 8, i1 false)
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %{{.*}}, i8 0, i64 8, i1 false), !enzyme_truetype [[INT]]
  %tmp = alloca [16 x i8], align 8
  %tmp_hi = getelementptr inbounds i8, ptr %tmp, i64 8
  call void @llvm.memset.p0.i64(ptr align 8 %tmp_hi, i8 0, i64 8, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %tmp, i64 16, i1 false), !enzyme_truetype !2
  ret void
}

; Shrinking memcpy-to-memset clips the memcpy's !enzyme_truetype.
define void @memcpy_to_memset_shrink(ptr noalias %dst) {
; CHECK-LABEL: @memcpy_to_memset_shrink(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %tmp, i8 0, i64 8, i1 false)
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 8, i1 false), !enzyme_truetype [[DOUBLE]]
  %tmp = alloca [32 x i8], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %tmp, i8 0, i64 8, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %tmp, i64 16, i1 false), !enzyme_truetype !2
  ret void
}

; Conflicting memset and memcpy annotations drop the annotation.
define void @memcpy_to_memset_conflict(ptr noalias %dst1, ptr noalias %dst2) {
; CHECK-LABEL: @memcpy_to_memset_conflict(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst1, i8 0, i64 16, i1 false), !enzyme_truetype [[INT]]
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst2, i8 0, i64 16, i1 false){{$}}
  call void @llvm.memset.p0.i64(ptr align 8 %dst1, i8 0, i64 16, i1 false), !enzyme_truetype !1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst2, ptr align 8 %dst1, i64 16, i1 false), !enzyme_truetype !0
  ret void
}

; Call-slot optimization on a memset preserves its !enzyme_truetype.
define void @call_slot_memset_truetype(ptr noalias %dst) {
; CHECK-LABEL: @call_slot_memset_truetype(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 16, i1 false), !enzyme_truetype [[DOUBLE]]
; CHECK-NOT: llvm.memcpy
  %tmp = alloca [16 x i8], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %tmp, i8 0, i64 16, i1 false), !enzyme_truetype !0
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %tmp, i64 16, i1 false)
  ret void
}

; Call-slot optimization propagates !enzyme_truetype from the eliminated memcpy.
define void @call_slot_memcpy_from_cpy_truetype(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @call_slot_memcpy_from_cpy_truetype(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
; CHECK-NOT: llvm.memcpy
  %tmp = alloca [16 x i8], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %tmp, ptr align 8 %src, i64 16, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %tmp, i64 16, i1 false), !enzyme_truetype !2
  ret void
}

; Call-slot optimization with conflicting annotations drops !enzyme_truetype.
define void @call_slot_conflict(ptr noalias %dst) {
; CHECK-LABEL: @call_slot_conflict(
; CHECK: call void @llvm.memset.p0.i64(ptr align 8 %dst, i8 0, i64 16, i1 false){{$}}
; CHECK-NOT: llvm.memcpy
  %tmp = alloca [16 x i8], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %tmp, i8 0, i64 16, i1 false), !enzyme_truetype !1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %tmp, i64 16, i1 false), !enzyme_truetype !0
  ret void
}

; memmove -> memcpy preserves !enzyme_truetype.
define void @memmove_to_memcpy_truetype(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @memmove_to_memcpy_truetype(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype [[MIXED16]]
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype !2
  ret void
}

; CHECK-DAG: [[DOUBLE]] = !{!"Float@double", i64 0}
; CHECK-DAG: [[INT]] = !{!"Integer", i64 0}
; CHECK-DAG: [[MIXED16]] = !{!"Float@double", i64 0, !"Integer", i64 8}
; CHECK-DAG: [[MIXED32]] = !{!"Float@double", i64 0, !"Integer", i64 8, !"Float@double", i64 16, !"Integer", i64 24}

!0 = !{!"Float@double", i64 0}
!1 = !{!"Integer", i64 0}
!2 = !{!"Float@double", i64 0, !"Integer", i64 8}
!3 = !{!"Unknown", i32 0, !4, i32 8, !5}
!4 = !{!"Float@double"}
!5 = !{!"Integer"}
