; RUN: opt < %s -passes=tailcallelim -S | FileCheck %s

; A call that captures the address of an alloca, but not its provenance, cannot
; give a later call access to the alloca: the later call can still be marked
; tail. A call that captures the provenance can.

declare void @use(ptr)
declare void @use_address(ptr captures(address))
declare void @use_address_is_null(ptr captures(address_is_null))
declare void @use_read_provenance(ptr captures(address, read_provenance))
declare ptr @ret_address(ptr captures(ret: address))
declare ptr @ret_provenance(ptr captures(ret: address, provenance))
declare void @other()

define void @test_address() {
; CHECK-LABEL: define void @test_address(
; CHECK: {{^ +}}call void @use_address(
; CHECK-NEXT:    tail call void @other()
  %a = alloca i32
  call void @use_address(ptr %a)
  call void @other()
  ret void
}

define void @test_address_is_null() {
; CHECK-LABEL: define void @test_address_is_null(
; CHECK: {{^ +}}call void @use_address_is_null(
; CHECK-NEXT:    tail call void @other()
  %a = alloca i32
  call void @use_address_is_null(ptr %a)
  call void @other()
  ret void
}

define void @test_read_provenance() {
; CHECK-LABEL: define void @test_read_provenance(
; CHECK: {{^ +}}call void @use_read_provenance(
; CHECK-NEXT: {{^ +}}call void @other()
  %a = alloca i32
  call void @use_read_provenance(ptr %a)
  call void @other()
  ret void
}

define void @test_provenance() {
; CHECK-LABEL: define void @test_provenance(
; CHECK: {{^ +}}call void @use(
; CHECK-NEXT: {{^ +}}call void @other()
  %a = alloca i32
  call void @use(ptr %a)
  call void @other()
  ret void
}

; The pointer returned by @ret_address has no provenance: passing it to @use
; does not give @use access to the alloca.
define void @test_ret_address() {
; CHECK-LABEL: define void @test_ret_address(
; CHECK:         [[R:%.*]] = call ptr @ret_address(
; CHECK-NEXT:    tail call void @use(ptr [[R]])
; CHECK-NEXT:    tail call void @other()
  %a = alloca i32
  %r = call ptr @ret_address(ptr %a)
  call void @use(ptr %r)
  call void @other()
  ret void
}

define void @test_ret_provenance() {
; CHECK-LABEL: define void @test_ret_provenance(
; CHECK:         [[R:%.*]] = call ptr @ret_provenance(
; CHECK-NEXT: {{^ +}}call void @use(ptr [[R]])
; CHECK-NEXT: {{^ +}}call void @other()
  %a = alloca i32
  %r = call ptr @ret_provenance(ptr %a)
  call void @use(ptr %r)
  call void @other()
  ret void
}
