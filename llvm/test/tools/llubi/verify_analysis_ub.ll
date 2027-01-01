; RUN: not llubi --verify-analysis=all < %s 2>&1 | FileCheck %s
; RUN: not llubi --verify-analysis=invalid < %s 2>&1 | FileCheck %s --check-prefix=INVALID

define i32 @main() {
  %p = alloca i32
  store i32 3, ptr %p
  %x = load i32, ptr %p
  %c = icmp eq i32 %x, 0
  call void @llvm.assume(i1 %c)
  ret i32 %x
}

; CHECK: Immediate UB detected:
; CHECK-NOT: Analysis verification failed

; INVALID: for the --verify-analysis option: Cannot find option named 'invalid'!
