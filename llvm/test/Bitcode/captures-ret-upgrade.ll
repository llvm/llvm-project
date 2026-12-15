; RUN: llvm-dis -o - %s.bc | FileCheck %s
; RUN: opt -passes=verify -disable-output %s.bc

; CHECK: define void @ret_void(ptr captures(none) %p)
define void @ret_void(ptr captures(ret: address, provenance) %p) {
  store i32 0, ptr %p
  ret void
}

; CHECK: define i64 @ret_int(ptr captures(address) %p)
define i64 @ret_int(ptr captures(address, ret: address, provenance) %p) {
  ret i64 0
}

; CHECK: define ptr @ret_ptr(ptr captures(ret: address, provenance) %p)
define ptr @ret_ptr(ptr captures(ret: address, provenance) %p) {
  ret ptr %p
}

; CHECK: declare void @decl(ptr captures(none))
declare void @decl(ptr captures(ret: address))

define void @caller(ptr %p) {
; CHECK: call void @ret_void(ptr captures(none) %p)
; CHECK: call i64 @ret_int(ptr captures(address) %p)
; CHECK: call ptr @ret_ptr(ptr captures(ret: address, provenance) %p)
; CHECK: call void @decl(ptr captures(none) %p)
  call void @ret_void(ptr captures(ret: address, provenance) %p)
  call i64 @ret_int(ptr captures(address, ret: address, provenance) %p)
  call ptr @ret_ptr(ptr captures(ret: address, provenance) %p)
  call void @decl(ptr captures(ret: address) %p)
  ret void
}
