;; The correlators find the counters in the default counter section, which BPF
;; does not use. BPF counters also carry a typed debug description from which
;; the backend emits BTF, and debug info correlation would attach a second,
;; untyped description. Reject both modes, and do not add the typed description
;; to the untyped one.

; RUN: not opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof \
; RUN:   -profile-correlate=debug-info -S 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,DEBUG-INFO
; RUN: not opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof \
; RUN:   -profile-correlate=binary -S 2>&1 | FileCheck %s

; CHECK: error: profile correlation is not supported on this target
; CHECK-NOT: error:
; DEBUG-INFO: @__profc_foo = {{[^!]*}}!dbg ![[#]]{{$}}
; DEBUG-INFO-NOT: DW_TAG_array_type

@__profn_foo = private constant [3 x i8] c"foo"

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)

define void @foo() !dbg !4 {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 1, i32 0)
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
