; RUN: llc -mtriple=powerpc64le-linux-gnu -verify-machineinstrs < %s | FileCheck %s

; An INLINEASM_BR is a terminator, and analyzeBranch can't analyze its block.
; Check that this target still compiles asm goto correctly: nothing follows the
; asm in its block except a branch to the default destination, which is
; omitted when that destination is the layout successor. The same checks are in
; callbr-asm-terminator.ll for each target that supports asm goto.

declare void @f()
declare void @g()
declare i32 @f2(i32)
declare i32 @g2(i32)

; The default destination is the layout successor, so the asm falls through.
define void @test_fallthrough_default() {
; CHECK-LABEL: test_fallthrough_default:
; CHECK:       {{.*}}NO_APP
; CHECK-NEXT:  {{^(\.LBB[0-9_]+:|[#@/]+ %bb\.[0-9]+:)}}
entry:
  callbr void asm sideeffect "", "!i"() to label %a [label %b]
a:
  call void @f()
  ret void
b:
  call void @g()
  ret void
}

; Each successor reads the output at its top. No copy of it follows the asm.
define i32 @test_output_on_both_paths(i32 %x) {
; CHECK-LABEL: test_output_on_both_paths:
; CHECK:       {{.*}}NO_APP
; CHECK-NEXT:  {{^(\.LBB[0-9_]+:|[#@/]+ %bb\.[0-9]+:|[[:space:]]+[a-z.]+[[:space:]]+\.LBB[0-9_]+$)}}
entry:
  %r = callbr i32 asm "", "=r,r,!i"(i32 %x) to label %a [label %b]
a:
  %ra = call i32 @f2(i32 %r)
  ret i32 %ra
b:
  %rb = call i32 @g2(i32 %r)
  ret i32 %rb
}

; The indirect target is a loop header, so its edge from the asm is critical
; and carries the output into a PHI.
define void @test_loop_indirect_target(i32 %n) {
; CHECK-LABEL: test_loop_indirect_target:
; CHECK:       {{.*}}NO_APP
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %r, %loop ], [ %r, %cont ]
  %i1 = add i32 %i, 1
  %r = callbr i32 asm "", "=r,r,!i"(i32 %i1) to label %cont [label %loop]
cont:
  %c = icmp ult i32 %r, %n
  br i1 %c, label %loop, label %exit
exit:
  ret void
}
