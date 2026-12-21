; RUN: split-file %s %t
; RUN: llubi --entry-function=itanium_lp64_ok < %t/lp64.ll 2>&1 | FileCheck %s --allow-empty --check-prefix=CLEAN
; RUN: llubi --max-mem=64 --entry-function=nothrow_oom_returns_null < %t/lp64.ll 2>&1 | FileCheck %s --allow-empty --check-prefix=CLEAN
; RUN: not llubi --max-mem=64 --entry-function=throwing_aligned_oom < %t/lp64.ll 2>&1 | FileCheck %s --check-prefix=OOM
; RUN: not llubi --entry-function=invalid_align_zero < %t/lp64.ll 2>&1 | FileCheck %s --check-prefix=BADALIGN
; RUN: not llubi --entry-function=invalid_align_non_pow2 < %t/lp64.ll 2>&1 | FileCheck %s --check-prefix=BADALIGN
; RUN: llubi --entry-function=itanium_ilp32_ok < %t/ilp32.ll 2>&1 | FileCheck %s --allow-empty --check-prefix=CLEAN
; RUN: llubi --max-mem=64 --entry-function=msvc_lp64_ok < %t/msvc64.ll 2>&1 | FileCheck %s --allow-empty --check-prefix=CLEAN
;
; CLEAN-NOT: Error:
; CLEAN-NOT: Immediate UB
; OOM: Error: Insufficient heap space.
; BADALIGN: Immediate UB detected: Invalid alignment passed to aligned operator new.

;--- lp64.ll
target triple = "x86_64-unknown-linux-gnu"

@nothrow = global i8 0

declare ptr @_Znwm(i64)
declare ptr @_ZnwmRKSt9nothrow_t(i64, ptr)
declare ptr @_ZnwmSt11align_val_t(i64, i64)
declare ptr @_ZnwmSt11align_val_tRKSt9nothrow_t(i64, i64, ptr)
declare ptr @_Znam(i64)
declare ptr @_ZnamRKSt9nothrow_t(i64, ptr)
declare ptr @_ZnamSt11align_val_t(i64, i64)
declare ptr @_ZnamSt11align_val_tRKSt9nothrow_t(i64, i64, ptr)

declare void @_ZdlPv(ptr)
declare void @_ZdlPvRKSt9nothrow_t(ptr, ptr)
declare void @_ZdlPvSt11align_val_t(ptr, i64)
declare void @_ZdlPvSt11align_val_tRKSt9nothrow_t(ptr, i64, ptr)
declare void @_ZdlPvm(ptr, i64)
declare void @_ZdlPvmSt11align_val_t(ptr, i64, i64)

declare void @_ZdaPv(ptr)
declare void @_ZdaPvRKSt9nothrow_t(ptr, ptr)
declare void @_ZdaPvSt11align_val_t(ptr, i64)
declare void @_ZdaPvSt11align_val_tRKSt9nothrow_t(ptr, i64, ptr)
declare void @_ZdaPvm(ptr, i64)
declare void @_ZdaPvmSt11align_val_t(ptr, i64, i64)

define i32 @itanium_lp64_ok() {
  %p1 = call ptr @_Znwm(i64 8)
  store i64 1, ptr %p1, align 8
  call void @_ZdlPv(ptr %p1)

  %p2 = call ptr @_ZnwmRKSt9nothrow_t(i64 8, ptr @nothrow)
  store i64 2, ptr %p2, align 8
  call void @_ZdlPvRKSt9nothrow_t(ptr %p2, ptr @nothrow)

  %p3 = call ptr @_ZnwmSt11align_val_t(i64 16, i64 64)
  %a3 = ptrtoaddr ptr %p3 to i64
  %r3 = and i64 %a3, 63
  store i64 3, ptr %p3, align 64
  call void @_ZdlPvSt11align_val_t(ptr %p3, i64 64)

  %p4 = call ptr @_ZnwmSt11align_val_tRKSt9nothrow_t(i64 16, i64 128, ptr @nothrow)
  %a4 = ptrtoaddr ptr %p4 to i64
  %r4 = and i64 %a4, 127
  store i64 4, ptr %p4, align 128
  call void @_ZdlPvSt11align_val_tRKSt9nothrow_t(ptr %p4, i64 128, ptr @nothrow)

  %p5 = call ptr @_Znwm(i64 16)
  call void @_ZdlPvm(ptr %p5, i64 16)

  %p6 = call ptr @_ZnwmSt11align_val_t(i64 32, i64 64)
  call void @_ZdlPvmSt11align_val_t(ptr %p6, i64 32, i64 64)

  %a_p1 = call ptr @_Znam(i64 8)
  store i64 5, ptr %a_p1, align 8
  call void @_ZdaPv(ptr %a_p1)

  %a_p2 = call ptr @_ZnamRKSt9nothrow_t(i64 8, ptr @nothrow)
  store i64 6, ptr %a_p2, align 8
  call void @_ZdaPvRKSt9nothrow_t(ptr %a_p2, ptr @nothrow)

  %a_p3 = call ptr @_ZnamSt11align_val_t(i64 16, i64 64)
  %aa3 = ptrtoaddr ptr %a_p3 to i64
  %ar3 = and i64 %aa3, 63
  store i64 7, ptr %a_p3, align 64
  call void @_ZdaPvSt11align_val_t(ptr %a_p3, i64 64)

  %a_p4 = call ptr @_ZnamSt11align_val_tRKSt9nothrow_t(i64 16, i64 128, ptr @nothrow)
  %aa4 = ptrtoaddr ptr %a_p4 to i64
  %ar4 = and i64 %aa4, 127
  store i64 8, ptr %a_p4, align 128
  call void @_ZdaPvSt11align_val_tRKSt9nothrow_t(ptr %a_p4, i64 128, ptr @nothrow)

  %a_p5 = call ptr @_Znam(i64 16)
  call void @_ZdaPvm(ptr %a_p5, i64 16)

  %a_p6 = call ptr @_ZnamSt11align_val_t(i64 32, i64 64)
  call void @_ZdaPvmSt11align_val_t(ptr %a_p6, i64 32, i64 64)

  ; Null deallocations must be no-ops across all delete forms.
  call void @_ZdlPvm(ptr null, i64 16)
  call void @_ZdlPvmSt11align_val_t(ptr null, i64 32, i64 64)
  call void @_ZdaPvm(ptr null, i64 16)
  call void @_ZdaPvmSt11align_val_t(ptr null, i64 32, i64 64)

  %m1 = or i64 %r3, %r4
  %m2 = or i64 %ar3, %ar4
  %m = or i64 %m1, %m2
  %bad = icmp ne i64 %m, 0
  %rc = zext i1 %bad to i32
  ret i32 %rc
}

define i32 @nothrow_oom_returns_null() {
  %p1 = call ptr @_ZnwmRKSt9nothrow_t(i64 128, ptr @nothrow)
  %p2 = call ptr @_ZnamRKSt9nothrow_t(i64 128, ptr @nothrow)
  %p3 = call ptr @_ZnwmSt11align_val_tRKSt9nothrow_t(i64 128, i64 64, ptr @nothrow)
  %p4 = call ptr @_ZnamSt11align_val_tRKSt9nothrow_t(i64 128, i64 64, ptr @nothrow)
  %n1 = icmp ne ptr %p1, null
  %n2 = icmp ne ptr %p2, null
  %n3 = icmp ne ptr %p3, null
  %n4 = icmp ne ptr %p4, null
  %o1 = or i1 %n1, %n2
  %o2 = or i1 %n3, %n4
  %bad = or i1 %o1, %o2
  %rc = zext i1 %bad to i32
  ret i32 %rc
}

define i32 @throwing_aligned_oom() {
  %p = call ptr @_ZnwmSt11align_val_t(i64 128, i64 64)
  ret i32 0
}

define i32 @invalid_align_zero() {
  %p = call ptr @_ZnwmSt11align_val_t(i64 8, i64 0)
  ret i32 0
}

define i32 @invalid_align_non_pow2() {
  %p = call ptr @_ZnamSt11align_val_tRKSt9nothrow_t(i64 8, i64 24, ptr @nothrow)
  ret i32 0
}

;--- ilp32.ll
target datalayout = "e-m:e-p:32:32-p270:32:32-p271:32:32-p272:64:64-i128:128-f64:32:64-f80:32-n8:16:32-S128"
target triple = "i386-unknown-linux-gnu"

@nothrow = global i8 0

declare ptr @_Znwj(i32)
declare ptr @_ZnwjRKSt9nothrow_t(i32, ptr)
declare ptr @_ZnwjSt11align_val_t(i32, i32)
declare ptr @_ZnwjSt11align_val_tRKSt9nothrow_t(i32, i32, ptr)
declare ptr @_Znaj(i32)
declare ptr @_ZnajRKSt9nothrow_t(i32, ptr)
declare ptr @_ZnajSt11align_val_t(i32, i32)
declare ptr @_ZnajSt11align_val_tRKSt9nothrow_t(i32, i32, ptr)

declare void @_ZdlPvj(ptr, i32)
declare void @_ZdlPvjSt11align_val_t(ptr, i32, i32)
declare void @_ZdaPvj(ptr, i32)
declare void @_ZdaPvjSt11align_val_t(ptr, i32, i32)

define i32 @itanium_ilp32_ok() {
  %p1 = call ptr @_Znwj(i32 8)
  call void @_ZdlPvj(ptr %p1, i32 8)

  %p2 = call ptr @_ZnwjRKSt9nothrow_t(i32 8, ptr @nothrow)
  call void @_ZdlPvj(ptr %p2, i32 8)

  %p3 = call ptr @_ZnwjSt11align_val_t(i32 16, i32 64)
  %a3 = ptrtoaddr ptr %p3 to i32
  %r3 = and i32 %a3, 63
  call void @_ZdlPvjSt11align_val_t(ptr %p3, i32 16, i32 64)

  %p4 = call ptr @_ZnwjSt11align_val_tRKSt9nothrow_t(i32 16, i32 128, ptr @nothrow)
  %a4 = ptrtoaddr ptr %p4 to i32
  %r4 = and i32 %a4, 127
  call void @_ZdlPvjSt11align_val_t(ptr %p4, i32 16, i32 128)

  %a1 = call ptr @_Znaj(i32 8)
  call void @_ZdaPvj(ptr %a1, i32 8)

  %a2 = call ptr @_ZnajRKSt9nothrow_t(i32 8, ptr @nothrow)
  call void @_ZdaPvj(ptr %a2, i32 8)

  %a3p = call ptr @_ZnajSt11align_val_t(i32 16, i32 64)
  call void @_ZdaPvjSt11align_val_t(ptr %a3p, i32 16, i32 64)

  %a4p = call ptr @_ZnajSt11align_val_tRKSt9nothrow_t(i32 16, i32 128, ptr @nothrow)
  call void @_ZdaPvjSt11align_val_t(ptr %a4p, i32 16, i32 128)

  %m = or i32 %r3, %r4
  %bad = icmp ne i32 %m, 0
  %rc = zext i1 %bad to i32
  ret i32 %rc
}

;--- msvc64.ll
target triple = "x86_64-pc-windows-msvc"

@nothrow = global i8 0

declare ptr @"??2@YAPEAX_K@Z"(i64)
declare ptr @"??2@YAPEAX_KAEBUnothrow_t@std@@@Z"(i64, ptr)
declare ptr @"??_U@YAPEAX_K@Z"(i64)
declare ptr @"??_U@YAPEAX_KAEBUnothrow_t@std@@@Z"(i64, ptr)

declare void @"??3@YAXPEAX@Z"(ptr)
declare void @"??3@YAXPEAXAEBUnothrow_t@std@@@Z"(ptr, ptr)
declare void @"??3@YAXPEAX_K@Z"(ptr, i64)
declare void @"??_V@YAXPEAX@Z"(ptr)
declare void @"??_V@YAXPEAXAEBUnothrow_t@std@@@Z"(ptr, ptr)
declare void @"??_V@YAXPEAX_K@Z"(ptr, i64)

define i32 @msvc_lp64_ok() {
  %p1 = call ptr @"??2@YAPEAX_K@Z"(i64 8)
  store i64 11, ptr %p1, align 8
  call void @"??3@YAXPEAX@Z"(ptr %p1)

  %p2 = call ptr @"??2@YAPEAX_KAEBUnothrow_t@std@@@Z"(i64 8, ptr @nothrow)
  call void @"??3@YAXPEAXAEBUnothrow_t@std@@@Z"(ptr %p2, ptr @nothrow)

  %p3 = call ptr @"??2@YAPEAX_K@Z"(i64 16)
  call void @"??3@YAXPEAX_K@Z"(ptr %p3, i64 16)

  %a1 = call ptr @"??_U@YAPEAX_K@Z"(i64 8)
  call void @"??_V@YAXPEAX@Z"(ptr %a1)

  %a2 = call ptr @"??_U@YAPEAX_KAEBUnothrow_t@std@@@Z"(i64 8, ptr @nothrow)
  call void @"??_V@YAXPEAXAEBUnothrow_t@std@@@Z"(ptr %a2, ptr @nothrow)

  %a3 = call ptr @"??_U@YAPEAX_K@Z"(i64 16)
  call void @"??_V@YAXPEAX_K@Z"(ptr %a3, i64 16)

  ; Under --max-mem=64, nothrow OOM returns null.
  %oom = call ptr @"??2@YAPEAX_KAEBUnothrow_t@std@@@Z"(i64 128, ptr @nothrow)
  %bad = icmp ne ptr %oom, null
  %rc = zext i1 %bad to i32
  ret i32 %rc
}
