;; MC/DC bitmap updates are a byte-wide read-modify-write, and BPF has no
;; byte-wide atomic OR. Reject MC/DC on BPF, even in a module that has no other
;; profiling intrinsics, and drop the MC/DC intrinsics instead of lowering them.

; RUN: split-file %s %t
; RUN: not opt < %t/mcdc-only.ll -mtriple=bpfel-unknown-unknown \
; RUN:   -passes=instrprof -S 2>&1 | FileCheck %s
; RUN: not opt < %t/mcdc-and-counters.ll -mtriple=bpfel-unknown-unknown \
; RUN:   -passes=instrprof -S 2>&1 | FileCheck %s
; RUN: opt < %t/mcdc-only.ll -mtriple=x86_64-unknown-linux-gnu \
; RUN:   -passes=instrprof -S 2>&1 | FileCheck %s --check-prefix=X86

; CHECK: error: MC/DC is not supported for profile instrumentation on this target
; CHECK-NOT: error:
; CHECK-NOT: __profbm_
; CHECK-NOT: call void @llvm.instrprof.mcdc
; X86-NOT: error:

;--- mcdc-only.ll
@__profn_foo = private constant [3 x i8] c"foo"

declare void @llvm.instrprof.mcdc.parameters(ptr, i64, i32)

define void @foo() {
  call void @llvm.instrprof.mcdc.parameters(ptr @__profn_foo, i64 0, i32 1)
  ret void
}

;--- mcdc-and-counters.ll
@__profn_foo = private constant [3 x i8] c"foo"

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)
declare void @llvm.instrprof.mcdc.parameters(ptr, i64, i32)
declare void @llvm.instrprof.mcdc.tvbitmap.update(ptr, i64, i32, ptr)

define void @foo(ptr %mcdc.addr) !dbg !4 {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 1, i32 0)
  call void @llvm.instrprof.mcdc.parameters(ptr @__profn_foo, i64 0, i32 1)
  call void @llvm.instrprof.mcdc.tvbitmap.update(ptr @__profn_foo, i64 0, i32 0, ptr %mcdc.addr)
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
