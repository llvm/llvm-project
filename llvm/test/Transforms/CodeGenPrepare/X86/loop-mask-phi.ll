; RUN: opt -S -verify-each -passes='require<profile-summary>,function(codegenprepare)' -mattr=+avx2 < %s | FileCheck %s --check-prefixes=AVX2,COMMON
; RUN: opt -S -verify-each -passes='require<profile-summary>,function(codegenprepare)' -mattr=+avx2,+avx512f,+avx512vl < %s | FileCheck %s --check-prefixes=VL,COMMON

target triple = "x86_64-unknown-linux-gnu"

; Reduced from an explicit SIMD loop with per-lane convergence.
;   __m256 active = _mm256_cmp_ps(x, limit, _CMP_LT_OQ);
;   while (_mm256_movemask_ps(active)) {
;     x = _mm256_blendv_ps(x, _mm256_add_ps(x, step), active);
;     active = _mm256_cmp_ps(x, limit, _CMP_LT_OQ);
;   }
; Carry the full compare result on AVX2. Both movemask tests still use
; the original comparisons. AVX-512VL already has legal mask registers.
define <8 x float> @advance_guarded(<8 x float> %x, <8 x float> %step, <8 x float> %limit) {
; AVX2-LABEL: @advance_guarded(
; AVX2:       %initial = fcmp olt <8 x float> %x, %limit
; AVX2-DAG:   %initial.bits = bitcast <8 x i1> %initial to i8
; AVX2-DAG:   [[INIT:%.*]] = sext <8 x i1> %initial to <8 x i32>
; AVX2:       br i1 %skip,
; AVX2:       loop:
; AVX2:       [[MASK:%.*]] = phi <8 x i32> [ [[BACK:%[^,]+]], %loop ], [ [[INIT]], %entry ]
; AVX2:       [[COND:%.*]] = icmp slt <8 x i32> [[MASK]], zeroinitializer
; AVX2:       %updated = select <8 x i1> [[COND]], <8 x float> %candidate, <8 x float> %value
; AVX2:       %next = fcmp olt <8 x float> %updated, %limit
; AVX2-DAG:   %bits = bitcast <8 x i1> %next to i8
; AVX2-DAG:   [[BACK]] = sext <8 x i1> %next to <8 x i32>
; AVX2:       br i1 %done,
;
; VL-LABEL: @advance_guarded(
; VL:       %active = phi <8 x i1> [ %next, %loop ], [ %initial, %entry ]
; VL:       %updated = select <8 x i1> %active,
entry:
  %initial = fcmp olt <8 x float> %x, %limit
  %initial.bits = bitcast <8 x i1> %initial to i8
  %skip = icmp eq i8 %initial.bits, 0
  br i1 %skip, label %exit, label %loop

loop:
  %active = phi <8 x i1> [ %next, %loop ], [ %initial, %entry ]
  %value = phi <8 x float> [ %updated, %loop ], [ %x, %entry ]
  %candidate = fadd <8 x float> %value, %step
  %updated = select <8 x i1> %active, <8 x float> %candidate, <8 x float> %value
  %next = fcmp olt <8 x float> %updated, %limit
  %bits = bitcast <8 x i1> %next to i8
  %done = icmp eq i8 %bits, 0
  br i1 %done, label %exit, label %loop

exit:
  %result = phi <8 x float> [ %x, %entry ], [ %updated, %loop ]
  ret <8 x float> %result
}

; An additional use of the PHI needs the narrow mask.
define <8 x float> @extra_phi_use(<8 x float> %x, <8 x float> %step, <8 x float> %limit, ptr %out) {
; COMMON-LABEL: @extra_phi_use(
; COMMON:       %active = phi <8 x i1> [ %initial, %entry ], [ %next, %loop ]
; COMMON:       %updated = select <8 x i1> %active,
; COMMON:       %saved = bitcast <8 x i1> %active to i8
entry:
  %initial = fcmp olt <8 x float> %x, %limit
  br label %loop

loop:
  %active = phi <8 x i1> [ %initial, %entry ], [ %next, %loop ]
  %value = phi <8 x float> [ %x, %entry ], [ %updated, %loop ]
  %candidate = fadd <8 x float> %value, %step
  %updated = select <8 x i1> %active, <8 x float> %candidate, <8 x float> %value
  %saved = bitcast <8 x i1> %active to i8
  store volatile i8 %saved, ptr %out
  %next = fcmp olt <8 x float> %updated, %limit
  %bits = bitcast <8 x i1> %next to i8
  %done = icmp eq i8 %bits, 0
  br i1 %done, label %exit, label %loop

exit:
  ret <8 x float> %updated
}

; A find-last reduction with a scalar condition selecting a whole mask.
; Preserve the frozen value used by the reduction. Recover i1 only on exit.
define i32 @findlast(ptr %x, ptr %filter, i64 %n) {
; AVX2-LABEL: @findlast(
; AVX2:       %data = phi <8 x i32>
; AVX2:       [[PHI:%.*]] = phi <8 x i32> [ zeroinitializer, %entry ], [ [[NEXT:%[^,]+]], %loop ]
; AVX2:       %f = freeze <8 x i1> %cmp
; AVX2:       %any = call i1 @llvm.vector.reduce.or.v8i1(<8 x i1> %f)
; AVX2:       [[EXT:%.*]] = sext <8 x i1> %f to <8 x i32>
; AVX2:       [[NEXT]] = select i1 %any, <8 x i32> [[EXT]], <8 x i32> [[PHI]]
; AVX2:       exit:
; AVX2:       [[OUT:%.*]] = icmp slt <8 x i32> [[NEXT]], zeroinitializer
; AVX2:       call i32 @llvm.experimental.vector.extract.last.active.v8i32(<8 x i32> %d, <8 x i1> [[OUT]], i32 0)
; VL-LABEL: @findlast(
; VL:       %mask = phi <8 x i1>
; VL:       %m = select i1 %any, <8 x i1> %f, <8 x i1> %mask
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %data = phi <8 x i32> [ zeroinitializer, %entry ], [ %d, %loop ]
  %mask = phi <8 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %p = getelementptr i32, ptr %filter, i64 %i
  %q = getelementptr i32, ptr %x, i64 %i
  %a = load <8 x i32>, ptr %p, align 4
  %b = load <8 x i32>, ptr %q, align 4
  %cmp = icmp ne <8 x i32> %a, zeroinitializer
  %f = freeze <8 x i1> %cmp
  %any = call i1 @llvm.vector.reduce.or.v8i1(<8 x i1> %f)
  %m = select i1 %any, <8 x i1> %f, <8 x i1> %mask
  %d = select i1 %any, <8 x i32> %b, <8 x i32> %data
  %inc = add nuw i64 %i, 8
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %r = call i32 @llvm.experimental.vector.extract.last.active.v8i32(<8 x i32> %d, <8 x i1> %m, i32 0)
  ret i32 %r
}

declare i1 @llvm.vector.reduce.or.v8i1(<8 x i1>)
declare i32 @llvm.experimental.vector.extract.last.active.v8i32(<8 x i32>, <8 x i1>, i32)

; After InstCombine the old mask can be the true arm.
define i8 @keep_if_empty(ptr %filter, i64 %n) {
; AVX2-LABEL: @keep_if_empty(
; AVX2:       [[OLD:%.*]] = phi <8 x i32> [ zeroinitializer, %entry ], [ [[UPDATE:%[^,]+]], %loop ]
; AVX2:       [[NEW:%.*]] = sext <8 x i1> %cmp to <8 x i32>
; AVX2:       [[UPDATE]] = select i1 %empty, <8 x i32> [[OLD]], <8 x i32> [[NEW]]
; AVX2:       exit:
; AVX2:       [[FINAL:%.*]] = icmp slt <8 x i32> [[UPDATE]], zeroinitializer
; AVX2:       bitcast <8 x i1> [[FINAL]] to i8
; VL-LABEL: @keep_if_empty(
; VL:       %mask = phi <8 x i1>
; VL:       %m = select i1 %empty, <8 x i1> %mask, <8 x i1> %cmp
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %mask = phi <8 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %p = getelementptr i32, ptr %filter, i64 %i
  %a = load <8 x i32>, ptr %p, align 4
  %cmp = icmp ne <8 x i32> %a, zeroinitializer
  %bits = bitcast <8 x i1> %cmp to i8
  %empty = icmp eq i8 %bits, 0
  %m = select i1 %empty, <8 x i1> %mask, <8 x i1> %cmp
  %inc = add nuw i64 %i, 8
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %result = bitcast <8 x i1> %m to i8
  ret i8 %result
}

; A dynamic initial mask may require another extension on entry.
define i8 @dynamic_seed(ptr %filter, i64 %n, <8 x i1> %seed) {
; COMMON-LABEL: @dynamic_seed(
; COMMON:       %mask = phi <8 x i1>
; COMMON:       %m = select {{.*}}%mask, <8 x i1> %cmp
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %mask = phi <8 x i1> [ %seed, %entry ], [ %m, %loop ]
  %p = getelementptr i32, ptr %filter, i64 %i
  %a = load <8 x i32>, ptr %p, align 4
  %cmp = icmp ne <8 x i32> %a, zeroinitializer
  %bits = bitcast <8 x i1> %cmp to i8
  %empty = icmp eq i8 %bits, 0
  %m = select i1 %empty, <8 x i1> %mask, <8 x i1> %cmp
  %inc = add nuw i64 %i, 8
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %result = bitcast <8 x i1> %m to i8
  ret i8 %result
}

; The selected mask is also needed inside the loop.
define i8 @extra_update_use(ptr %filter, i64 %n, ptr %out) {
; COMMON-LABEL: @extra_update_use(
; COMMON:       %mask = phi <8 x i1>
; COMMON:       %m = select {{.*}}%mask, <8 x i1> %cmp
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %mask = phi <8 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %p = getelementptr i32, ptr %filter, i64 %i
  %a = load <8 x i32>, ptr %p, align 4
  %cmp = icmp ne <8 x i32> %a, zeroinitializer
  %bits = bitcast <8 x i1> %cmp to i8
  %empty = icmp eq i8 %bits, 0
  %m = select i1 %empty, <8 x i1> %mask, <8 x i1> %cmp
  %log = bitcast <8 x i1> %m to i8
  store volatile i8 %log, ptr %out
  %inc = add nuw i64 %i, 8
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %result = bitcast <8 x i1> %m to i8
  ret i8 %result
}

; A per-lane update is not a scalar choice between whole masks.
define i8 @vector_condition(ptr %filter, i64 %n, <8 x i1> %keep) {
; COMMON-LABEL: @vector_condition(
; COMMON:       %mask = phi <8 x i1>
; COMMON:       %m = select {{.*}}%mask, <8 x i1> %cmp
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %mask = phi <8 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %p = getelementptr i32, ptr %filter, i64 %i
  %a = load <8 x i32>, ptr %p, align 4
  %cmp = icmp ne <8 x i32> %a, zeroinitializer
  %m = select <8 x i1> %keep, <8 x i1> %mask, <8 x i1> %cmp
  %inc = add nuw i64 %i, 8
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %result = bitcast <8 x i1> %m to i8
  ret i8 %result
}

; Four 64-bit lanes can also avoid narrowing on AVX2.
define i4 @keep_if_empty_v4i64(ptr %filter, i64 %n) {
; AVX2-LABEL: @keep_if_empty_v4i64(
; AVX2:       [[PHI:%.*]] = phi <4 x i64> [ zeroinitializer, %entry ], [ [[UPDATE:%[^,]+]], %loop ]
; AVX2:       [[EXT:%.*]] = sext <4 x i1> %cmp to <4 x i64>
; AVX2:       [[UPDATE]] = select i1 %empty, <4 x i64> [[PHI]], <4 x i64> [[EXT]]
; AVX2:       exit:
; AVX2:       [[LAST:%.*]] = icmp slt <4 x i64> [[UPDATE]], zeroinitializer
; AVX2:       bitcast <4 x i1> [[LAST]] to i4
; VL-LABEL: @keep_if_empty_v4i64(
; VL:       %mask = phi <4 x i1>
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %mask = phi <4 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %p = getelementptr i64, ptr %filter, i64 %i
  %a = load <4 x i64>, ptr %p, align 8
  %cmp = icmp ne <4 x i64> %a, zeroinitializer
  %bits = bitcast <4 x i1> %cmp to i4
  %empty = icmp eq i4 %bits, 0
  %m = select i1 %empty, <4 x i1> %mask, <4 x i1> %cmp
  %inc = add nuw i64 %i, 4
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %result = bitcast <4 x i1> %m to i4
  ret i4 %result
}

; The legalized mask already has 32-bit lanes on AVX2.
define i4 @same_width(ptr %filter, i64 %n) {
; COMMON-LABEL: @same_width(
; COMMON:       %mask = phi <4 x i1>
; COMMON:       %m = select {{.*}}%mask, <4 x i1> %cmp
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %mask = phi <4 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %p = getelementptr i32, ptr %filter, i64 %i
  %a = load <4 x i32>, ptr %p, align 4
  %cmp = icmp ne <4 x i32> %a, zeroinitializer
  %bits = bitcast <4 x i1> %cmp to i4
  %empty = icmp eq i4 %bits, 0
  %m = select i1 %empty, <4 x i1> %mask, <4 x i1> %cmp
  %inc = add nuw i64 %i, 4
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %result = bitcast <4 x i1> %m to i4
  ret i4 %result
}

; A mask used on an exit PHI edge cannot be recovered in that block.
define i8 @shared_exit(ptr %filter, i64 %n) {
; COMMON-LABEL: @shared_exit(
; COMMON:       %mask = phi <8 x i1>
; COMMON:       %m = select {{.*}}%mask, <8 x i1> %cmp
entry:
  %skip = icmp eq i64 %n, 0
  br i1 %skip, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %mask = phi <8 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %p = getelementptr i32, ptr %filter, i64 %i
  %a = load <8 x i32>, ptr %p, align 4
  %cmp = icmp ne <8 x i32> %a, zeroinitializer
  %bits = bitcast <8 x i1> %cmp to i8
  %empty = icmp eq i8 %bits, 0
  %m = select i1 %empty, <8 x i1> %mask, <8 x i1> %cmp
  %inc = add nuw i64 %i, 8
  %end = icmp eq i64 %inc, %n
  br i1 %end, label %exit, label %loop

exit:
  %final = phi <8 x i1> [ zeroinitializer, %entry ], [ %m, %loop ]
  %result = bitcast <8 x i1> %final to i8
  ret i8 %result
}
