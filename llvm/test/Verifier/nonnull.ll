; RUN: split-file %s %t
; RUN: llvm-as -disable-output %t/valid.ll
; RUN: not llvm-as -disable-output %t/invalid.ll 2>&1 | FileCheck %s

;--- valid.ll
declare nonnull ptr @ret_scalar(ptr nonnull)
declare nonnull <2 x ptr> @ret_fixed_vec(<2 x ptr> nonnull)
declare nonnull <vscale x 2 x ptr> @ret_scalable_vec(<vscale x 2 x ptr> nonnull)
declare nonnull <2 x ptr addrspace(1)> @ret_fixed_vec_as1(<2 x ptr addrspace(1)> nonnull)

define <2 x ptr> @call_vec(<2 x ptr> nonnull %p) {
  %r = call nonnull <2 x ptr> @ret_fixed_vec(<2 x ptr> nonnull %p)
  ret <2 x ptr> %r
}

;--- invalid.ll
; CHECK: Attribute 'nonnull' applied to incompatible type!
; CHECK-NEXT: ptr @nonnull_int_param
define void @nonnull_int_param(i32 nonnull %a) {
  ret void
}

; CHECK: Attribute 'nonnull' applied to incompatible type!
; CHECK-NEXT: ptr @nonnull_int_ret
define nonnull i32 @nonnull_int_ret(i32 %a) {
  ret i32 %a
}

; CHECK: Attribute 'nonnull' applied to incompatible type!
; CHECK-NEXT: ptr @nonnull_vec_int_param
define void @nonnull_vec_int_param(<2 x i32> nonnull %a) {
  ret void
}

; CHECK: Attribute 'nonnull' applied to incompatible type!
; CHECK-NEXT: ptr @nonnull_vec_int_ret
define nonnull <2 x i32> @nonnull_vec_int_ret(<2 x i32> %a) {
  ret <2 x i32> %a
}

; CHECK: Attribute 'nonnull' applied to incompatible type!
; CHECK-NEXT: ptr @nonnull_array_ptr
define void @nonnull_array_ptr([2 x ptr] nonnull %a) {
  ret void
}
