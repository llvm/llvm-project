; RUN: llc -mtriple=aarch64 -global-isel=0 -o /dev/null %s \
; RUN:     -pass-remarks=sdagisel -pass-remarks-missed=sdagisel 2>&1 \
; RUN:   | FileCheck %s --implicit-check-not=remark
; RUN: llc -mtriple=aarch64 -global-isel=1 -global-isel-abort=1 -o /dev/null %s \
; RUN:     -pass-remarks=gisel-ir-translator \
; RUN:     -pass-remarks-missed=gisel-ir-translator 2>&1 \
; RUN:   | FileCheck %s --implicit-check-not=remark
; RUN: llc -mtriple=aarch64 -global-isel=0 -o /dev/null %s \
; RUN:     -pass-remarks-output=%t.yaml -pass-remarks-filter=sdagisel
; RUN: FileCheck %s --input-file=%t.yaml --check-prefix=YAML

; Check that instruction selection reports calls it lowers as tail calls, and
; tail call candidates (calls marked as tail calls in tail call position) that
; it cannot lower as tail calls.

declare void @callee()
declare void @other()
declare i32 @callee_i32()
declare void @many_args(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)

; CHECK: remark: <unknown>:0:0: call to 'callee' lowered as a tail call
; YAML:      --- !Passed
; YAML-NEXT: Pass:            sdagisel
; YAML-NEXT: Name:            TailCall
; YAML-NEXT: Function:        sibcall
; YAML-NEXT: Args:
; YAML-NEXT:   - String:          'call to '''
; YAML-NEXT:   - Callee:          callee
; YAML-NEXT:   - String:          ''''
; YAML-NEXT:   - String:          ' lowered as a tail call'
; YAML-NEXT: ...
define void @sibcall() {
  tail call void @callee()
  ret void
}

; CHECK: remark: <unknown>:0:0: call to 'callee_i32' lowered as a tail call
define i32 @musttail() {
  %r = musttail call i32 @callee_i32()
  ret i32 %r
}

; CHECK: remark: <unknown>:0:0: indirect call lowered as a tail call
define void @indirect(ptr %fp) {
  tail call void %fp()
  ret void
}

; The callee needs stack space for its arguments, which the caller doesn't have.
; CHECK: remark: <unknown>:0:0: call to 'many_args' in tail position could not be lowered as a tail call
; YAML:      --- !Missed
; YAML-NEXT: Pass:            sdagisel
; YAML-NEXT: Name:            NoTailCall
; YAML-NEXT: Function:        stack_args
; YAML-NEXT: Args:
; YAML-NEXT:   - String:          'call to '''
; YAML-NEXT:   - Callee:          many_args
; YAML-NEXT:   - String:          ''''
; YAML-NEXT:   - String:          ' in tail position could not be lowered as a tail call'
; YAML-NEXT: ...
define void @stack_args() {
  tail call void @many_args(i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10)
  ret void
}

; CHECK: remark: <unknown>:0:0: call to 'other' in tail position could not be lowered as a tail call
define void @disabled() "disable-tail-calls"="true" {
  tail call void @other()
  ret void
}

; Calls that aren't in tail call position, or aren't marked as tail calls, are
; not tail call candidates and get no remark.
define i32 @not_candidates() {
  tail call void @callee()
  %r = tail call i32 @callee_i32()
  %a = add i32 %r, 1
  call void @other()
  ret i32 %a
}

define void @not_marked() {
  call void @callee()
  ret void
}
