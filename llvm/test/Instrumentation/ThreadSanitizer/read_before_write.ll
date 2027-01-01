; RUN: opt < %s -passes=tsan -S | FileCheck --check-prefixes=CHECK,CHECK-OPT %s
; RUN: opt < %s -passes=tsan -tsan-instrument-read-before-write -S | FileCheck %s --check-prefixes=CHECK,CHECK-UNOPT
; RUN: opt < %s -passes=tsan -tsan-compound-read-before-write -S | FileCheck %s --check-prefixes=CHECK,CHECK-COMPOUND
; RUN: opt < %s -passes=tsan -tsan-distinguish-volatile -tsan-compound-read-before-write -S | FileCheck %s --check-prefixes=CHECK,CHECK-COMPOUND-VOLATILE

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v64:64:64-v128:128:128-a0:0:64-s0:64:64-f80:128:128-n8:16:32:64-S128"

define void @IncrementMe(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 4
  %inc = add nsw i32 %0, 1
  store i32 %inc, ptr %ptr, align 4
  ret void
}
; CHECK-LABEL: define void @IncrementMe
; CHECK-OPT-NOT: __tsan_read4
; CHECK-COMPOUND-NOT: __tsan_read4
; CHECK-UNOPT: __tsan_read4
; CHECK-OPT: __tsan_write4
; CHECK-UNOPT: __tsan_write4
; CHECK-COMPOUND: __tsan_read_write4
; CHECK: ret void

define void @IncrementMeWithCallInBetween(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 4
  %inc = add nsw i32 %0, 1
  call void @foo()
  store i32 %inc, ptr %ptr, align 4
  ret void
}

; CHECK-LABEL: define void @IncrementMeWithCallInBetween
; CHECK: __tsan_read4
; CHECK: __tsan_write4
; CHECK: ret void

; An atomic access or a fence may synchronize, so it ends the window like a call.
define void @IncrementMeWithAtomicInBetween(ptr nocapture %ptr, ptr %flag) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 4
  %f = load atomic i32, ptr %flag acquire, align 4
  %inc = add nsw i32 %0, %f
  store i32 %inc, ptr %ptr, align 4
  ret void
}

; CHECK-LABEL: define void @IncrementMeWithAtomicInBetween
; CHECK: __tsan_read4
; CHECK: __tsan_atomic32_load
; CHECK: __tsan_write4
; CHECK: ret void

define void @IncrementMeWithFenceInBetween(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 4
  fence acquire
  %inc = add nsw i32 %0, 1
  store i32 %inc, ptr %ptr, align 4
  ret void
}

; CHECK-LABEL: define void @IncrementMeWithFenceInBetween
; CHECK: __tsan_read4
; CHECK: __tsan_atomic_thread_fence
; CHECK: __tsan_write4
; CHECK: ret void

; The write covers the read only if it checks every byte the read accesses.
define void @WiderWriteCoversRead(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 8
  %ext = zext i32 %0 to i64
  store i64 %ext, ptr %ptr, align 8
  ret void
}

; CHECK-LABEL: define void @WiderWriteCoversRead
; CHECK-OPT-NOT: __tsan_read4
; CHECK-COMPOUND-NOT: __tsan_read4
; CHECK-UNOPT: __tsan_read4
; CHECK-OPT: __tsan_write8
; CHECK-COMPOUND: __tsan_read_write8
; CHECK: ret void

define void @WideWriteCoversRead(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i64, ptr %ptr, align 16
  %ext = zext i64 %0 to i128
  store i128 %ext, ptr %ptr, align 16
  ret void
}

; CHECK-LABEL: define void @WideWriteCoversRead
; CHECK-OPT-NOT: __tsan_read8
; CHECK-COMPOUND-NOT: __tsan_read8
; CHECK-UNOPT: __tsan_read8
; CHECK-OPT: __tsan_write16
; CHECK-COMPOUND: __tsan_read_write16
; CHECK: ret void

define void @UnalignedWriteCoversRead(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 4
  %inc = add i32 %0, 1
  store i32 %inc, ptr %ptr, align 1
  ret void
}

; CHECK-LABEL: define void @UnalignedWriteCoversRead
; CHECK-OPT-NOT: __tsan_read4
; CHECK-COMPOUND-NOT: __tsan_read4
; CHECK-UNOPT: __tsan_read4
; CHECK-OPT: __tsan_unaligned_write4
; CHECK-COMPOUND: __tsan_unaligned_read_write4
; CHECK: ret void

; An unaligned read may span two shadow cells, and the check of the write stops
; at the first cell that reports a race; the read keeps its check.
define void @UnalignedReadIsNotCovered(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 1
  %inc = add i32 %0, 1
  store i32 %inc, ptr %ptr, align 1
  ret void
}

; CHECK-LABEL: define void @UnalignedReadIsNotCovered
; CHECK-OPT: __tsan_unaligned_read4
; CHECK-OPT: __tsan_unaligned_write4
; CHECK-COMPOUND-NOT: __tsan_unaligned_read4
; CHECK-COMPOUND: __tsan_unaligned_read_write4
; CHECK: ret void

; The alignment of the store holds for the read too, as the pointer is the same.
define void @AlignedWriteCoversUnalignedRead(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 1
  %inc = add i32 %0, 1
  store i32 %inc, ptr %ptr, align 4
  ret void
}

; CHECK-LABEL: define void @AlignedWriteCoversUnalignedRead
; CHECK-OPT-NOT: __tsan_unaligned_read4
; CHECK-UNOPT: __tsan_unaligned_read4
; CHECK-OPT: __tsan_write4
; CHECK: ret void

; The same for a 16-byte read, which always spans two shadow cells.
define void @WideReadIsNotCovered(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i128, ptr %ptr, align 16
  %inc = add i128 %0, 1
  store i128 %inc, ptr %ptr, align 16
  ret void
}

; CHECK-LABEL: define void @WideReadIsNotCovered
; CHECK-OPT: __tsan_read16
; CHECK-OPT: __tsan_write16
; CHECK-COMPOUND-NOT: __tsan_read16
; CHECK-COMPOUND: __tsan_read_write16
; CHECK: ret void

define void @NarrowerWriteDoesNotCoverRead(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i64, ptr %ptr, align 8
  %t = trunc i64 %0 to i32
  %inc = add i32 %t, 1
  store i32 %inc, ptr %ptr, align 8
  ret void
}

; CHECK-LABEL: define void @NarrowerWriteDoesNotCoverRead
; CHECK: __tsan_read8
; CHECK: __tsan_write4
; CHECK: ret void

; A store of an unusual size is not instrumented, so it covers nothing.
define void @UninstrumentedWriteDoesNotCoverRead(ptr nocapture %ptr, <8 x i32> %v) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 4
  store <8 x i32> %v, ptr %ptr, align 32
  ret void
}

; CHECK-LABEL: define void @UninstrumentedWriteDoesNotCoverRead
; CHECK: __tsan_read4
; CHECK: ret void

; A vtable pointer update is not checked if the value does not change.
define void @VptrUpdateDoesNotCoverRead(ptr nocapture %ptr, ptr %vt) nounwind uwtable sanitize_thread {
entry:
  %0 = load ptr, ptr %ptr, align 8
  store ptr %vt, ptr %ptr, align 8, !tbaa !0
  ret void
}

; CHECK-LABEL: define void @VptrUpdateDoesNotCoverRead
; CHECK: __tsan_read8
; CHECK: __tsan_vptr_update
; CHECK: ret void

declare void @foo()

define void @VolatileLoad(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load volatile i32, ptr %ptr, align 4
  %inc = add nsw i32 %0, 1
  store i32 %inc, ptr %ptr, align 4
  ret void
}
; CHECK-LABEL: define void @VolatileLoad
; CHECK-COMPOUND-NOT: __tsan_read4
; CHECK-COMPOUND-VOLATILE: __tsan_volatile_read4
; CHECK-COMPOUND: __tsan_read_write4
; CHECK-COMPOUND-VOLATILE: __tsan_write4
; CHECK: ret void

define void @VolatileStore(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load i32, ptr %ptr, align 4
  %inc = add nsw i32 %0, 1
  store volatile i32 %inc, ptr %ptr, align 4
  ret void
}
; CHECK-LABEL: define void @VolatileStore
; CHECK-COMPOUND-NOT: __tsan_read4
; CHECK-COMPOUND-VOLATILE: __tsan_read4
; CHECK-COMPOUND: __tsan_read_write4
; CHECK-COMPOUND-VOLATILE: __tsan_volatile_write4
; CHECK: ret void

define void @VolatileBoth(ptr nocapture %ptr) nounwind uwtable sanitize_thread {
entry:
  %0 = load volatile i32, ptr %ptr, align 4
  %inc = add nsw i32 %0, 1
  store volatile i32 %inc, ptr %ptr, align 4
  ret void
}
; CHECK-LABEL: define void @VolatileBoth
; CHECK-COMPOUND-NOT: __tsan_read4
; CHECK-COMPOUND-VOLATILE: __tsan_volatile_read4
; CHECK-COMPOUND: __tsan_read_write4
; CHECK-COMPOUND-VOLATILE: __tsan_volatile_write4
; CHECK: ret void

!0 = !{!1, !1, i64 0}
!1 = !{!"vtable pointer", !2, i64 0}
!2 = !{!"Simple C++ TBAA"}
