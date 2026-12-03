; RUN: llc -mtriple=bpfel -mcpu=v4 < %s | FileCheck %s

; A table with entries other than block addresses is not a jump table, so
; another function can load its address.

@tbl = private constant [2 x ptr] [ptr blockaddress(@owner, %a), ptr @g]
@g = global i32 0

; CHECK-LABEL: user:
; CHECK: r{{[0-9]}} = .Ltbl ll{{$}}
define void @user(ptr %p) {
  store volatile ptr @tbl, ptr %p
  ret void
}

define void @owner(i1 %c, ptr %p) {
entry:
  br i1 %c, label %a, label %b

a:
  store volatile i32 1, ptr %p
  ret void

b:
  ret void
}

; CHECK: .Ltbl:
; CHECK-NEXT: .quad .Ltmp0{{$}}
; CHECK-NEXT: .quad g{{$}}
