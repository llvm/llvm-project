; RUN: not llc -mtriple=thumbv7em-none-eabi -align-loops=2147483648 -filetype=null %s 2>&1 | FileCheck -check-prefix=OFFSET %s
; RUN: not llc -mtriple=thumbv6m-none-eabi -align-loops=2147483648 -filetype=null %s 2>&1 | FileCheck -check-prefix=OFFSET %s
; RUN: not llc -mtriple=armv7-none-eabi -align-loops=2147483648 -filetype=null %s 2>&1 | FileCheck -check-prefix=OFFSET %s
; RUN: not llc -mtriple=thumbv7em-none-eabi -align-all-functions=32 -filetype=null %s 2>&1 | FileCheck -check-prefix=ALIGN %s

; Two blocks aligned to 2^31 place the second block at offset 2^32, which does
; not fit in the 32-bit block offsets.

; OFFSET: error: <unknown>:0:0: basic block offset ({{[0-9]+}}) exceeds limit (4294967295) in function 'two_loops'
; OFFSET: error: <unknown>:0:0: basic block offset ({{[0-9]+}}) exceeds limit (4294967295) in function '@0'

; ALIGN: error: <unknown>:0:0: alignment (4294967296) exceeds limit (2147483648) in function 'two_loops'
; ALIGN: error: <unknown>:0:0: alignment (4294967296) exceeds limit (2147483648) in function '@0'

declare void @foo()

define void @two_loops(i32 %n) nounwind {
entry:
  br label %loop1

loop1:
  %iv1 = phi i32 [ 0, %entry ], [ %iv1.next, %loop1 ]
  call void @foo()
  %iv1.next = add i32 %iv1, 1
  %cond1 = icmp ne i32 %iv1.next, %n
  br i1 %cond1, label %loop1, label %mid

mid:
  call void @foo()
  br label %loop2

loop2:
  %iv2 = phi i32 [ 0, %mid ], [ %iv2.next, %loop2 ]
  call void @foo()
  %iv2.next = add i32 %iv2, 1
  %cond2 = icmp ne i32 %iv2.next, %n
  br i1 %cond2, label %loop2, label %exit

exit:
  ret void
}

; Check the diagnostic for an unnamed function.
define void @0(i32 %n) nounwind {
entry:
  br label %loop1

loop1:
  %iv1 = phi i32 [ 0, %entry ], [ %iv1.next, %loop1 ]
  call void @foo()
  %iv1.next = add i32 %iv1, 1
  %cond1 = icmp ne i32 %iv1.next, %n
  br i1 %cond1, label %loop1, label %mid

mid:
  call void @foo()
  br label %loop2

loop2:
  %iv2 = phi i32 [ 0, %mid ], [ %iv2.next, %loop2 ]
  call void @foo()
  %iv2.next = add i32 %iv2, 1
  %cond2 = icmp ne i32 %iv2.next, %n
  br i1 %cond2, label %loop2, label %exit

exit:
  ret void
}
