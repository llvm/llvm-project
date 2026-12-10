;; Check BPF-specific lowering of profile instrumentation. BPF has no profiling
;; runtime and its static linker rejects SHT_GROUP and requires BTF -- derived
;; from debug info -- for every global symbol.

; RUN: opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof -S | FileCheck %s
; RUN: opt < %s -mtriple=x86_64-unknown-linux-gnu -passes=instrprof -S \
; RUN:   | FileCheck %s --check-prefix=X86

;; Sampling keeps its state in thread-local storage and runtime counter
;; relocation is done by the runtime, so neither is applied.
; RUN: opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof \
; RUN:   -sampled-instrumentation -runtime-counter-relocation -S \
; RUN:   | FileCheck %s --implicit-check-not=__llvm_profile_sampling \
; RUN:       --implicit-check-not=__llvm_profile_counter_bias

@__profn_foo = private constant [3 x i8] c"foo"

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)

;; Counters go in a section libbpf turns into a BPF map, stay external so libbpf
;; can bind the map at load time, and carry debug info so the backend emits BTF
;; for them. Without BTF the BPF static linker rejects the external symbol.
; CHECK: @__profc_foo = dso_local global [4 x i64] zeroinitializer, section ".bss.prf_cnts"{{.*}}!dbg

;; BPF has no PC-relative data relocation, so the data record refers to its
;; counter by absolute address rather than by a label difference.
; CHECK: @__profd_foo = private global {{.*}} i64 ptrtoint (ptr @__profc_foo to i64),
; CHECK-NOT: sub (i64 ptrtoint

;; No COMDAT anywhere -- bpftool gen object cannot handle SHT_GROUP.
; CHECK-NOT: comdat

define void @foo() !dbg !4 {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 4, i32 0)
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 4, i32 1)
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 4, i32 2)
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 4, i32 3)
  ret void
}

;; Every probe is lowered, and each is atomic because BPF programs run
;; concurrently on every CPU.
; CHECK-LABEL: define void @foo()
; CHECK-COUNT-4: atomicrmw add ptr {{.*}} monotonic
; CHECK-NOT:     atomicrmw
; CHECK:         ret void

;; No runtime hook: there is no runtime to link against.
; CHECK-NOT: @__llvm_profile_runtime

;; Non-BPF targets keep the stock behaviour: default counter section, COMDAT,
;; and non-atomic increments.
; X86: @__profc_foo = private global [4 x i64] zeroinitializer, section "__llvm_prf_cnts", comdat
; X86-LABEL: define void @foo()
; X86-COUNT-4: add i64 %pgocount
; X86-NOT:     atomicrmw

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !2)
!1 = !DIFile(filename: "t.bpf.c", directory: "/")
!2 = !{}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{null}
