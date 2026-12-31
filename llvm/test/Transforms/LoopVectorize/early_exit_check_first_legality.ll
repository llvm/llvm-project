; REQUIRES: asserts
; RUN: opt -S < %s -p loop-vectorize -debug-only=loop-vectorize -enable-early-exit-vectorization-with-side-effects \
; RUN:   -enable-check-first-early-exit-vectorization -force-vector-width=4 -disable-output 2>&1 | FileCheck %s --check-prefix=CHECK-DEBUG
; RUN: opt -S < %s -p loop-vectorize -pass-remarks-analysis='loop-vectorize' -enable-early-exit-vectorization-with-side-effects \
; RUN:   -enable-check-first-early-exit-vectorization -force-vector-width=4 -disable-output 2>&1 | FileCheck %s --check-prefix=CHECK-REMARK
; RUN: opt -S < %s -p loop-vectorize -debug-only=loop-vectorize -enable-early-exit-vectorization-with-side-effects \
; RUN:   -force-vector-width=4 -disable-output 2>&1 | FileCheck %s --check-prefix=CHECK-OFF

;; Positive: both condition loads are affine and do not alias the store, so the
;; check-first candidate remark is emitted. The loop still bails afterwards,
;; because the existing condition matcher only accepts one load.
define void @check_first_two_loads_added(ptr dereferenceable(40) noalias %array,
                                         ptr align 2 dereferenceable(40) readonly %pred,
                                         ptr align 2 dereferenceable(40) readonly %pred2) {
; CHECK-DEBUG-LABEL: LV: Checking a loop in 'check_first_two_loads_added'
; CHECK-DEBUG:       LV: Found a candidate early-exit loop for check-first vectorization
; CHECK-DEBUG:       LV: Not vectorizing: Early exit loop with store but no supported condition load
; CHECK-REMARK:      remark: <unknown>:0:0: Found a candidate early-exit loop for check-first vectorization
; CHECK-OFF-LABEL:   LV: Checking a loop in 'check_first_two_loads_added'
; CHECK-OFF-NOT:     candidate early-exit loop
entry:
  br label %for.body

for.body:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %for.inc ]
  %st.addr = getelementptr inbounds nuw i16, ptr %array, i64 %iv
  %data = load i16, ptr %st.addr, align 2
  %inc = add nsw i16 %data, 1
  store i16 %inc, ptr %st.addr, align 2
  %ee.addr = getelementptr inbounds nuw i16, ptr %pred, i64 %iv
  %ee.val = load i16, ptr %ee.addr, align 2
  %ee.addr2 = getelementptr inbounds nuw i16, ptr %pred2, i64 %iv
  %ee.val2 = load i16, ptr %ee.addr2, align 2
  %ee.sum = add nsw i16 %ee.val, %ee.val2
  %ee.cond = icmp sgt i16 %ee.sum, 500
  br i1 %ee.cond, label %exit, label %for.inc

for.inc:
  %iv.next = add nuw nsw i64 %iv, 1
  %counted.cond = icmp eq i64 %iv.next, 20
  br i1 %counted.cond, label %exit, label %for.body

exit:
  ret void
}

;; Negative: the exit condition depends on the induction variable, a phi that
;; is not a load, so the slice walk rejects the loop.
define void @check_first_phi_in_slice(ptr dereferenceable(40) noalias %array,
                                      ptr align 2 dereferenceable(40) readonly %pred) {
; CHECK-DEBUG-LABEL: LV: Checking a loop in 'check_first_phi_in_slice'
; CHECK-DEBUG:       LV: Exit condition depends on a phi
; CHECK-REMARK:      remark: <unknown>:0:0: Exit condition depends on a phi
; CHECK-OFF-LABEL:   LV: Checking a loop in 'check_first_phi_in_slice'
; CHECK-OFF-NOT:     depends on a phi
entry:
  br label %for.body

for.body:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %for.inc ]
  %st.addr = getelementptr inbounds nuw i16, ptr %array, i64 %iv
  %data = load i16, ptr %st.addr, align 2
  %inc = add nsw i16 %data, 1
  store i16 %inc, ptr %st.addr, align 2
  %ee.addr = getelementptr inbounds nuw i16, ptr %pred, i64 %iv
  %ee.val = load i16, ptr %ee.addr, align 2
  %ee.ext = zext i16 %ee.val to i64
  %ee.sum = add nsw i64 %ee.ext, %iv
  %ee.cond = icmp sgt i64 %ee.sum, 500
  br i1 %ee.cond, label %exit, label %for.inc

for.inc:
  %iv.next = add nuw nsw i64 %iv, 1
  %counted.cond = icmp eq i64 %iv.next, 20
  br i1 %counted.cond, label %exit, label %for.body

exit:
  ret void
}

;; Negative: the second condition load is indexed by another load, so its
;; address is not an add recurrence in the loop.
define void @check_first_non_affine_second_load(ptr dereferenceable(40) noalias %array,
                                                ptr align 2 dereferenceable(40) readonly %pred,
                                                ptr align 2 dereferenceable(40) readonly %pred2,
                                                ptr align 8 dereferenceable(160) readonly %idx) {
; CHECK-DEBUG-LABEL: LV: Checking a loop in 'check_first_non_affine_second_load'
; CHECK-DEBUG:       LV: Not vectorizing: Uncountable exit condition depends on load with an address that is not an add recurrence in the loop
; CHECK-REMARK:      remark: <unknown>:0:0: loop not vectorized: Uncountable exit condition depends on load with an address that is not an add recurrence in the loop
; CHECK-OFF-LABEL:   LV: Checking a loop in 'check_first_non_affine_second_load'
; CHECK-OFF-NOT:     candidate early-exit loop
entry:
  br label %for.body

for.body:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %for.inc ]
  %st.addr = getelementptr inbounds nuw i16, ptr %array, i64 %iv
  %data = load i16, ptr %st.addr, align 2
  %inc = add nsw i16 %data, 1
  store i16 %inc, ptr %st.addr, align 2
  %ee.addr = getelementptr inbounds nuw i16, ptr %pred, i64 %iv
  %ee.val = load i16, ptr %ee.addr, align 2
  %idx.addr = getelementptr inbounds nuw i64, ptr %idx, i64 %iv
  %idx.val = load i64, ptr %idx.addr, align 8
  %ee.addr2 = getelementptr inbounds nuw i16, ptr %pred2, i64 %idx.val
  %ee.val2 = load i16, ptr %ee.addr2, align 2
  %ee.sum = add nsw i16 %ee.val, %ee.val2
  %ee.cond = icmp sgt i16 %ee.sum, 500
  br i1 %ee.cond, label %exit, label %for.inc

for.inc:
  %iv.next = add nuw nsw i64 %iv, 1
  %counted.cond = icmp eq i64 %iv.next, 20
  br i1 %counted.cond, label %exit, label %for.body

exit:
  ret void
}

;; Negative: the second condition load reads the array the loop stores to, so
;; the alias check against the store fails.
define void @check_first_store_aliases_slice_load(ptr dereferenceable(40) %array,
                                                  ptr align 2 dereferenceable(40) readonly %pred) {
; CHECK-DEBUG-LABEL: LV: Checking a loop in 'check_first_store_aliases_slice_load'
; CHECK-DEBUG:       LV: Not vectorizing: Cannot determine whether critical uncountable exit load address does not alias with a memory write
; CHECK-REMARK:      remark: <unknown>:0:0: loop not vectorized: Cannot determine whether critical uncountable exit load address does not alias with a memory write
; CHECK-OFF-LABEL:   LV: Checking a loop in 'check_first_store_aliases_slice_load'
; CHECK-OFF-NOT:     candidate early-exit loop
entry:
  br label %for.body

for.body:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %for.inc ]
  %st.addr = getelementptr inbounds nuw i16, ptr %array, i64 %iv
  %data = load i16, ptr %st.addr, align 2
  %inc = add nsw i16 %data, 1
  store i16 %inc, ptr %st.addr, align 2
  %ee.addr = getelementptr inbounds nuw i16, ptr %pred, i64 %iv
  %ee.val = load i16, ptr %ee.addr, align 2
  %ee.sum = add nsw i16 %ee.val, %data
  %ee.cond = icmp sgt i16 %ee.sum, 500
  br i1 %ee.cond, label %exit, label %for.inc

for.inc:
  %iv.next = add nuw nsw i64 %iv, 1
  %counted.cond = icmp eq i64 %iv.next, 20
  br i1 %counted.cond, label %exit, label %for.body

exit:
  ret void
}
