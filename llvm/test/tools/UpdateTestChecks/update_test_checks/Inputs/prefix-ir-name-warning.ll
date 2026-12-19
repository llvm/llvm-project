; RUN: opt -S < %s | FileCheck %s

define i32 @foo(i32 %x) {
  %tmp1 = add i32 %x, 1
  %1 = add i32 %tmp1, 2
  ret i32 %1
}
