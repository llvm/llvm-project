;; Timestamps are recorded by the profiling runtime, which BPF does not have.
;; Reject temporal profiling instead of producing a profile with empty traces,
;; and drop the timestamp probes.

; RUN: not opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof -S 2>&1 \
; RUN:   | FileCheck %s
; RUN: opt < %s -mtriple=x86_64-unknown-linux-gnu -passes=instrprof -S 2>&1 \
; RUN:   | FileCheck %s --check-prefix=X86

; CHECK: error: temporal profiling is not supported on this target
; CHECK-NOT: error:
; CHECK-NOT: __llvm_profile_set_timestamp
; X86-NOT: error:
; X86: call void @__llvm_profile_set_timestamp(ptr @__profc_foo)

@__profn_foo = private constant [3 x i8] c"foo"
@__profn_bar = private constant [3 x i8] c"bar"

declare void @llvm.instrprof.timestamp(ptr, i64, i32, i32)
declare void @llvm.instrprof.increment(ptr, i64, i32, i32)

define void @foo() !dbg !4 {
  call void @llvm.instrprof.timestamp(ptr @__profn_foo, i64 0, i32 2, i32 0)
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 2, i32 1)
  ret void
}

define void @bar() !dbg !7 {
  call void @llvm.instrprof.timestamp(ptr @__profn_bar, i64 0, i32 2, i32 0)
  call void @llvm.instrprof.increment(ptr @__profn_bar, i64 0, i32 2, i32 1)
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
!7 = distinct !DISubprogram(name: "bar", scope: !1, file: !1, line: 2, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
