; RUN: not llc -mtriple=thumbv6m-none-eabi -filetype=null %s 2>&1 | FileCheck %s
; RUN: not llc -mtriple=thumbv6m-none-eabi -align-all-functions=32 -filetype=null %s 2>&1 | FileCheck -check-prefix=ALIGN %s

; Functions which are too large to lay out with 32-bit block offsets
; are diagnosed.

; ALIGN: error: <unknown>:0:0: alignment (4294967296) exceeds limit (2147483648) in function 'block_size_grows'

; CHECK: error: <unknown>:0:0: basic block size (6442450948) exceeds limit (4294967295) in function 'block_size'
define void @block_size() {
  %a = call i32 @llvm.arm.space(i32 3221225472, i32 poison)
  %b = call i32 @llvm.arm.space(i32 3221225472, i32 poison)
  ret void
}

; The function fits until the branch is relaxed to a long branch.
; CHECK: error: <unknown>:0:0: basic block offset (4294967296) exceeds limit (4294967295) in function 'block_size_grows'
define void @block_size_grows() {
entry:
  br label %loop

loop:
  %a = call i32 @llvm.arm.space(i32 4294967290, i32 poison)
  br label %loop
}

; Two blocks aligned to 2^31 place the last block past 2^32.
; CHECK: error: <unknown>:0:0: basic block offset (4294967300) exceeds limit (4294967295) in function 'block_align_offset'
define void @block_align_offset(i1 %c) {
entry:
  br label %loop1

loop1:
  br i1 %c, label %loop1, label %loop2, !llvm.loop !0

loop2:
  br i1 %c, label %loop2, label %exit, !llvm.loop !2

exit:
  ret void
}

; The layout fits until the constant pool entry is cloned into an island next
; to the frame setup load, which the unwind info emission looks up.
; CHECK: error: <unknown>:0:0: basic block offset (4294967296) exceeds limit (4294967295) in function 'clone_then_overflow'
define void @clone_then_overflow() {
  %p = alloca [100000 x i8]
  call void @use(ptr %p)
  %a = call i32 @llvm.arm.space(i32 4294967266, i32 poison)
  ret void
}

declare i32 @llvm.arm.space(i32 immarg, i32)
declare void @use(ptr)

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.align", i32 2147483648}
!2 = distinct !{!2, !1}
