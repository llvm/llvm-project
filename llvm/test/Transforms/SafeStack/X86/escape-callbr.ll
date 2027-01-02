; RUN: opt -safe-stack -S -mtriple=x86_64-pc-linux-gnu < %s -o - | FileCheck %s
; RUN: opt -passes='require<libcall-lowering-info>,safe-stack' -S -mtriple=x86_64-pc-linux-gnu < %s -o - | FileCheck %s

; Addr-of a local variable passed to inline assembly by a callbr instruction.
define i32 @foo() safestack {
; CHECK-LABEL: define i32 @foo(
; CHECK: __safestack_unsafe_stack_ptr
entry:
  %x = alloca i32, align 4
  store i32 0, ptr %x, align 4
  callbr void asm sideeffect "", "r,!i,~{memory}"(ptr %x)
          to label %cont [label %out]

cont:
  %val = load i32, ptr %x, align 4
  ret i32 %val

out:
  ret i32 -1
}
