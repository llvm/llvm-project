; RUN: llc < %s -mtriple=x86_64 -stop-after=finalize-isel | FileCheck %s

define i32 @test_filter_block_end(i1 %c, i32 %a, i32 %b) {
entry:
  br i1 %c, label %t, label %f

t:
  %x = add i32 %a, %b
  ret i32 %x

f:
  %y = sub i32 %a, %b
  ret i32 %y
}
