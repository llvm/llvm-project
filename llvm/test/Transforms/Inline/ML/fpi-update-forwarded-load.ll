; Check that the cached properties of the caller are refreshed after the inliner
; erases a load it forwarded into a call argument.
; RUN: opt -enable-ml-inliner=release -mlgo-model=_test_inc -passes='scc-oz-module-inliner,print<inline-advisor>' \
; RUN:     -keep-inline-advisor-for-printing -ml-advisor-keep-fpi-cache \
; RUN:     -max-devirt-iterations=0 -disable-output < %s 2>&1 | FileCheck %s

define void @init(ptr %p) alwaysinline {
  store ptr @callee, ptr %p
  ret void
}

define void @callee(ptr %f) noinline {
  ret void
}

; Forwarding @callee makes the indirect call direct, which adds an edge.
define void @caller(ptr %p) {
  call void @init(ptr %p)
  %f = load ptr, ptr %p
  call void @callee(ptr %f)
  call void %f(ptr null)
  ret void
}

; CHECK: [MLInlineAdvisor] Nodes: 3 Edges: 2
; CHECK: [MLInlineAdvisor] FPI:
; CHECK: caller:
; CHECK: LoadInstCount: 0
; CHECK: TotalInstructionCount: 4
