; RUN: llvm-dis -o - %s.bc | FileCheck %s
; RUN: opt -passes=verify -disable-output %s.bc

; CHECK: define void @ret_void(ptr %p)
define void @ret_void(ptr captures(ret: address, provenance) %p) {
  store i32 0, ptr %p
  ret void
}

; CHECK: define void @ret_void_mixed(ptr %p)
define void @ret_void_mixed(ptr captures(address, ret: address, provenance) %p) {
  ret void
}

; CHECK: define i64 @ret_int(ptr %p)
define i64 @ret_int(ptr captures(ret: address) %p) {
  %i = ptrtoint ptr %p to i64
  ret i64 %i
}

; CHECK: define i64 @ret_int_valid(ptr captures(address) %p)
define i64 @ret_int_valid(ptr captures(address) %p) {
  ret i64 0
}

; CHECK: define { ptr, i64 } @ret_agg(ptr %p)
define { ptr, i64 } @ret_agg(ptr captures(ret: address, provenance) %p) {
  %rv = insertvalue { ptr, i64 } poison, ptr %p, 0
  ret { ptr, i64 } %rv
}

; CHECK: define <2 x ptr> @ret_vec(ptr %p)
define <2 x ptr> @ret_vec(ptr captures(ret: address_is_null) %p) {
  ret <2 x ptr> zeroinitializer
}

; CHECK: define ptr @ret_ptr(ptr captures(ret: address, provenance) %p)
define ptr @ret_ptr(ptr captures(ret: address, provenance) %p) {
  ret ptr %p
}

; CHECK: declare void @decl(ptr)
declare void @decl(ptr captures(ret: address))

; CHECK-LABEL: define void @caller(
; CHECK: call void @ret_void(ptr %p)
; CHECK: call i64 @ret_int(ptr %p)
; CHECK: call i64 @ret_int_valid(ptr captures(address) %p)
; CHECK: call { ptr, i64 } @ret_agg(ptr %p)
; CHECK: call ptr @ret_ptr(ptr captures(ret: address, provenance) %p)
; CHECK: call void @decl(ptr %p)
; CHECK: call void @ret_ptr(ptr %p)
; CHECK: call ptr @ret_void(ptr captures(ret: address) %p)
define void @caller(ptr %p) {
  call void @ret_void(ptr captures(ret: address, provenance) %p)
  call i64 @ret_int(ptr captures(ret: address) %p)
  call i64 @ret_int_valid(ptr captures(address) %p)
  call { ptr, i64 } @ret_agg(ptr captures(ret: address, provenance) %p)
  call ptr @ret_ptr(ptr captures(ret: address, provenance) %p)
  call void @decl(ptr captures(ret: address) %p)
  call void @ret_ptr(ptr captures(ret: address) %p)
  call ptr @ret_void(ptr captures(ret: address) %p)
  ret void
}
