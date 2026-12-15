; RUN: not llvm-as < %s -disable-output 2>&1 | FileCheck %s

declare ptr @llvm.borsan.retag.reg.i64(ptr, i64, i8, ptr, ptr)
declare void @llvm.borsan.retag.mem.i64(ptr, i64, i8, ptr, ptr)

define ptr @retag_reg_non_imm_size(ptr %p, i64 %sz) {
  ; CHECK: immarg operand has non-immediate parameter
  ; CHECK-NEXT: i64 %sz
  ; CHECK-NEXT: %r = call ptr @llvm.borsan.retag.reg.i64(ptr %p, i64 %sz, i8 10, ptr null, ptr null)
  %r = call ptr @llvm.borsan.retag.reg.i64(ptr %p, i64 %sz, i8 10, ptr null, ptr null)
  ret ptr %r
}

define ptr @retag_reg_non_imm_perms(ptr %p, i8 %perms) {
  ; CHECK: immarg operand has non-immediate parameter
  ; CHECK-NEXT: i8 %perms
  ; CHECK-NEXT: %r = call ptr @llvm.borsan.retag.reg.i64(ptr %p, i64 8, i8 %perms, ptr null, ptr null)
  %r = call ptr @llvm.borsan.retag.reg.i64(ptr %p, i64 8, i8 %perms, ptr null, ptr null)
  ret ptr %r
}

define void @retag_mem_non_imm_size(ptr %p, i64 %sz) {
  ; CHECK: immarg operand has non-immediate parameter
  ; CHECK-NEXT: i64 %sz
  ; CHECK-NEXT: call void @llvm.borsan.retag.mem.i64(ptr %p, i64 %sz, i8 10, ptr null, ptr null)
  call void @llvm.borsan.retag.mem.i64(ptr %p, i64 %sz, i8 10, ptr null, ptr null)
  ret void
}

define void @retag_mem_non_imm_perms(ptr %p, i8 %perms) {
  ; CHECK: immarg operand has non-immediate parameter
  ; CHECK-NEXT: i8 %perms
  ; CHECK-NEXT: call void @llvm.borsan.retag.mem.i64(ptr %p, i64 8, i8 %perms, ptr null, ptr null)
  call void @llvm.borsan.retag.mem.i64(ptr %p, i64 8, i8 %perms, ptr null, ptr null)
  ret void
}
