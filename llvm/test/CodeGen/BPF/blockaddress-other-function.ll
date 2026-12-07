; RUN: not llc -mtriple=bpfel -mcpu=v4 -filetype=null %s 2>&1 | FileCheck %s

; gotox only jumps to an entry in a jump table of its own function, so the
; address of a block cannot be taken in another function.

@tbl_owner = private constant [2 x ptr] [ptr blockaddress(@owner, %a), ptr blockaddress(@owner, %b)]
@tbl_mixed = private constant [2 x ptr] [ptr blockaddress(@owner, %a), ptr blockaddress(@other, %x)]

; CHECK: error: {{.*}} in function user {{.*}}: address of a block of another function is not supported{{$}}
; CHECK: error: {{.*}} in function user {{.*}}: address of a block of another function is not supported{{$}}
; CHECK: error: {{.*}} in function owner {{.*}}: address of a block of another function is not supported{{$}}
define void @user(ptr %p) {
  store volatile ptr blockaddress(@owner, %a), ptr %p
  store volatile ptr @tbl_owner, ptr %p
  ret void
}

define void @owner(i64 %i, ptr %p) {
entry:
  store volatile ptr @tbl_mixed, ptr %p
  %gep = getelementptr [2 x ptr], ptr @tbl_owner, i64 0, i64 %i
  %tgt = load ptr, ptr %gep
  indirectbr ptr %tgt, [label %a, label %b]

a:
  store volatile i32 1, ptr %p
  ret void

b:
  store volatile i32 2, ptr %p
  ret void
}

define void @other(i1 %c, ptr %p) {
entry:
  br i1 %c, label %x, label %y

x:
  store volatile i32 3, ptr %p
  ret void

y:
  ret void
}
