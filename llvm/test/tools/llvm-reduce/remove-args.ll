; Test that llvm-reduce can remove uninteresting function arguments from function definitions as well as their calls.
;
; RUN: llvm-reduce --abort-on-invalid-reduction -delta-passes=arguments --test FileCheck --test-arg --check-prefix=INTERESTING --test-arg %s --test-arg --input-file %s -o %t
; RUN: cat %t | FileCheck -implicit-check-not=uninteresting %s

; INTERESTING-DAG: %interesting
; INTERESTING-DAG: call void @interesting

; CHECK: @interesting(i32 %interesting)
define void @interesting(i32 %uninteresting1, i32 %interesting, i32 %uninteresting2) {
entry:
  ; CHECK: call void @interesting(i32 0)
  call void @interesting(i32 -1, i32 0, i32 -1)
  ret void
}
