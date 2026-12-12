;; BPF counters are described in debug info so that the backend emits BTF for
;; them. A counter is described in its function's subprogram, which must retain
;; it for the variable to reach DWARF, or in the compile unit, which must list it
;; in its globals, if the function has no debug info of its own.

; RUN: opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof -S 2>&1 \
; RUN:   | FileCheck %s

; CHECK-NOT: error:
; CHECK: @__profc_foo = {{.*}}, !dbg ![[FOO_GVE:[0-9]+]]
; CHECK: @__profc_nodbg = {{.*}}, !dbg ![[NODBG_GVE:[0-9]+]]

; CHECK: ![[FOO_GVE]] = !DIGlobalVariableExpression(var: ![[FOO_VAR:[0-9]+]],
; CHECK: ![[FOO_VAR]] = distinct !DIGlobalVariable(name: "__profc_foo", scope: ![[SP:[0-9]+]],
; CHECK: ![[SP]] = distinct !DISubprogram(name: "foo",{{.*}} retainedNodes: ![[RETAINED:[0-9]+]])
; CHECK: ![[CU:[0-9]+]] = distinct !DICompileUnit({{.*}}, globals: ![[GLOBALS:[0-9]+]])
; CHECK: ![[GLOBALS]] = !{![[NODBG_GVE]]}
; CHECK: ![[NODBG_GVE]] = !DIGlobalVariableExpression(var: ![[NODBG_VAR:[0-9]+]],
; CHECK: ![[NODBG_VAR]] = distinct !DIGlobalVariable(name: "__profc_nodbg", scope: ![[CU]],
; CHECK: ![[RETAINED]] = !{![[FOO_GVE]]}

@__profn_foo = private constant [3 x i8] c"foo"
@__profn_nodbg = private constant [5 x i8] c"nodbg"

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)

define void @foo() !dbg !4 {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 1, i32 0)
  ret void
}

define void @nodbg() {
  call void @llvm.instrprof.increment(ptr @__profn_nodbg, i64 0, i32 1, i32 0)
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !2)
!1 = !DIFile(filename: "t.bpf.c", directory: "/")
!2 = !{}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{null}
