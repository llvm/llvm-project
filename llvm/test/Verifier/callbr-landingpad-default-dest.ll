; RUN: opt -passes=verify -disable-output %s

; llvm.callbr.landingpad may be the first instruction of any successor of its
; callbr, including the default destination, as long as the callbr's block is
; that successor's only predecessor.

declare i32 @llvm.callbr.landingpad.i32(i32)

define i32 @test_landingpad_in_default_dest() {
entry:
  %r = callbr i32 asm "", "=r,!i"() to label %fallthrough [label %indirect]
fallthrough:
  %a = call i32 @llvm.callbr.landingpad.i32(i32 %r)
  ret i32 %a
indirect:
  %b = call i32 @llvm.callbr.landingpad.i32(i32 %r)
  ret i32 %b
}
