; RUN: llc -mtriple=riscv64 -enable-machine-outliner -emit-call-site-info \
; RUN:   -stop-after=machine-outliner < %s | FileCheck %s

; Call-site info records which registers carry the arguments of a call, so
; that debug info can describe their values. When the argument set-up and the
; call move into an outlined function, the call left in the caller must not
; claim that it passes those arguments.

; CHECK-LABEL: name: t0
; CHECK:      callSites:
; CHECK-NEXT:   - { bb: '%bb.0', offset: 1, fwdArgRegs:
; CHECK-NEXT:       - { arg: 0, reg: '$x10' }
; CHECK-NEXT:       - { arg: 1, reg: '$x11' }
; CHECK-NEXT:       - { arg: 2, reg: '$x12' }
; CHECK-NEXT:       - { arg: 3, reg: '$x13' } }
; CHECK-NEXT:   - { bb: '%bb.1', offset: 0, fwdArgRegs: [] }
; CHECK-NEXT:   - { bb: '%bb.2', offset: 0, fwdArgRegs: [] }
; CHECK-NEXT: debugValueSubstitutions:
; CHECK:      PseudoCALL target-flags(riscv-call) @foo,

declare void @foo(i32, i32, i32, i32) nounwind
declare void @bar() nounwind
declare void @baz() nounwind

define void @t0(i1 %c) nounwind minsize {
entry:
  call void @foo(i32 11, i32 12, i32 13, i32 14)
  br i1 %c, label %if.then, label %if.else
if.then:
  call void @bar()
  ret void
if.else:
  call void @baz()
  ret void
}

define void @t1(i1 %c) nounwind minsize {
entry:
  call void @foo(i32 11, i32 12, i32 13, i32 14)
  br i1 %c, label %if.then, label %if.else
if.then:
  call void @bar()
  ret void
if.else:
  call void @baz()
  ret void
}

define void @t2(i1 %c) nounwind minsize {
entry:
  call void @foo(i32 11, i32 12, i32 13, i32 14)
  br i1 %c, label %if.then, label %if.else
if.then:
  call void @bar()
  ret void
if.else:
  call void @baz()
  ret void
}
