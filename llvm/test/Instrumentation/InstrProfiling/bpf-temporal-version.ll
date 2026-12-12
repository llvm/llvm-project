;; With function entry coverage no timestamps are inserted, but the profile
;; version still claims temporal profiling. Reject it as with timestamps.

; RUN: not opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof -S 2>&1 \
; RUN:   | FileCheck %s
; RUN: sed 's/-5692549928996306933/3530822107858468875/' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NO-TEMPORAL
; RUN: opt < %s -mtriple=x86_64-unknown-linux-gnu -passes=instrprof -S 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NO-TEMPORAL

; CHECK: error: temporal profiling is not supported on this target
; CHECK-NOT: error:
; NO-TEMPORAL-NOT: error:
; NO-TEMPORAL: @__profc_foo =

;; IR, byte coverage and function entry coverage, with (-5692549928996306933)
;; and without (3530822107858468875) VARIANT_MASK_TEMPORAL_PROF.
@__llvm_profile_raw_version = hidden constant i64 -5692549928996306933
@__profn_foo = private constant [3 x i8] c"foo"

declare void @llvm.instrprof.cover(ptr, i64, i32, i32)

define void @foo() !dbg !4 {
  call void @llvm.instrprof.cover(ptr @__profn_foo, i64 0, i32 1, i32 0)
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
