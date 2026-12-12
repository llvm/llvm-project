;; BPF counters must carry debug info so the backend can emit BTF for them;
;; without it the BPF static linker rejects the object with an unhelpful error.
;; Diagnose it here instead, once per module. A compile unit that emits no debug
;; info, as clang creates for -Rpass without -g, does not count.

; RUN: split-file %s %t
; RUN: not opt < %t/no-cu.ll -mtriple=bpfel-unknown-unknown -passes=instrprof \
; RUN:   -S 2>&1 | FileCheck %s
; RUN: not opt < %t/nodebug-cu.ll -mtriple=bpfel-unknown-unknown \
; RUN:   -passes=instrprof -S 2>&1 | FileCheck %s

; CHECK: error: profile instrumentation on this target requires debug info; build with -g
; CHECK-NOT: error:

;--- no-cu.ll

@__profn_foo = private constant [3 x i8] c"foo"
@__profn_bar = private constant [3 x i8] c"bar"

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)

define void @foo() {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 1, i32 0)
  ret void
}

define internal void @bar() {
  call void @llvm.instrprof.increment(ptr @__profn_bar, i64 0, i32 1, i32 0)
  ret void
}

;--- nodebug-cu.ll
@__profn_foo = private constant [3 x i8] c"foo"
@__profn_bar = private constant [3 x i8] c"bar"

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)

define void @foo() !dbg !4 {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 1, i32 0)
  ret void
}

define void @bar() !dbg !7 {
  call void @llvm.instrprof.increment(ptr @__profn_bar, i64 0, i32 1, i32 0)
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: NoDebug)
!1 = !DIFile(filename: "t.bpf.c", directory: "/")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{null}
!7 = distinct !DISubprogram(name: "bar", scope: !1, file: !1, line: 2, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
