; REQUIRES: arm-registered-target

; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=arm-none-eabi < %s | FileCheck -check-prefixes=CHECK,EABI %s
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=arm-none-linux-gnueabi < %s | FileCheck -check-prefixes=CHECK,LINUX %s

; The 8 byte compare and swap and test and set are only available on Linux.

; CHECK: declare arm_aapcscc i64 @__sync_fetch_and_add_8(ptr captures(none), i64)
; CHECK: declare arm_aapcscc i32 @__sync_lock_test_and_set_4(ptr captures(none), i32)
; EABI-NOT: @__sync_lock_test_and_set_8
; LINUX: declare arm_aapcscc i64 @__sync_lock_test_and_set_8(ptr captures(none), i64)
; CHECK: declare arm_aapcscc i32 @__sync_val_compare_and_swap_4(ptr captures(none), i32, i32)
; EABI-NOT: @__sync_val_compare_and_swap_8
; LINUX: declare arm_aapcscc i64 @__sync_val_compare_and_swap_8(ptr captures(none), i64, i64)

define void @f() {
  ret void
}
