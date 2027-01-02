; RUN: opt -passes=mergefunc -S < %s | FileCheck %s

; Merging functions would merge the nomerge calls they contain.

; CHECK-LABEL: define i32 @nomerge_a(
; CHECK:         call void @llvm.trap() #[[NOMERGE:[0-9]+]]
define i32 @nomerge_a(i32 %v, i32 %n) {
entry:
  %cmp = icmp uge i32 %v, %n
  br i1 %cmp, label %fail, label %ok

ok:
  %r = shl i32 %v, 1
  ret i32 %r

fail:
  call void @llvm.trap() #0
  unreachable
}

; CHECK-LABEL: define i32 @nomerge_b(
; CHECK-NOT:     call i32 @nomerge_a(
; CHECK:         call void @llvm.trap() #[[NOMERGE]]
define i32 @nomerge_b(i32 %v, i32 %n) {
entry:
  %cmp = icmp uge i32 %v, %n
  br i1 %cmp, label %fail, label %ok

ok:
  %r = shl i32 %v, 1
  ret i32 %r

fail:
  call void @llvm.trap() #0
  unreachable
}

; CHECK-LABEL: define i32 @plain_a(
; CHECK:         call void @llvm.trap(){{$}}
define i32 @plain_a(i32 %v, i32 %n) {
entry:
  %cmp = icmp uge i32 %v, %n
  br i1 %cmp, label %fail, label %ok

ok:
  %r = shl i32 %v, 1
  ret i32 %r

fail:
  call void @llvm.trap()
  unreachable
}

; CHECK-LABEL: define i32 @plain_b(
; CHECK-NEXT:    [[RES:%.*]] = tail call i32 @plain_a(
; CHECK-NEXT:    ret i32 [[RES]]
define i32 @plain_b(i32 %v, i32 %n) {
entry:
  %cmp = icmp uge i32 %v, %n
  br i1 %cmp, label %fail, label %ok

ok:
  %r = shl i32 %v, 1
  ret i32 %r

fail:
  call void @llvm.trap()
  unreachable
}

declare void @llvm.trap()

; CHECK: attributes #[[NOMERGE]] = { nomerge }
attributes #0 = { nomerge }
