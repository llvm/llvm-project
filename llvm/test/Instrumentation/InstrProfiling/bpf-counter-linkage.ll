;; BPF counters must be external so libbpf can bind them, but a function without
;; plain external linkage -- a local function, or a weak or inline one whose
;; other copies keep their own data records -- gets a counter whose name is
;; unique to its source file. Each data record then refers to a counter of its
;; own, and linking two objects does not fail on a duplicate counter symbol.

; RUN: opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=206339809892401587739630041526026811660
; RUN: opt < %s -mtriple=x86_64-unknown-linux-gnu -passes=instrprof -S \
; RUN:   | FileCheck %s --check-prefix=X86

;; The source file is the compile unit's directory and file name, not the
;; source file name, which depends on how the file was named on the command
;; line. A file name that is absolute, in POSIX or Windows style, is used as is.
;; Paths are joined with '/' on every host, so the names do not depend on it.
; RUN: sed 's|directory: "/dir"|directory: "/other"|' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=62035818660911524584560121359071039744
; RUN: sed 's|filename: "t.bpf.c"|filename: "/abs/t.bpf.c"|' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=35110627311686172992437389277142716807
; RUN: sed 's|filename: "t.bpf.c"|filename: "C:/abs/t.bpf.c"|' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=38722386863795092239523931294465138008

;; The joined path is normalized, so a file compiled by absolute path with
;; -ffile-prefix-map=$PWD=. ("./t.bpf.c" in ".") gets the same names as when it
;; is compiled by relative path ("t.bpf.c" in ".").
; RUN: sed 's|filename: "t.bpf.c", directory: "/dir"|filename: "./t.bpf.c", directory: "."|' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=331194749079842867057526657785745022931
; RUN: sed 's|filename: "t.bpf.c", directory: "/dir"|filename: "t.bpf.c", directory: "."|' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=331194749079842867057526657785745022931

;; A compile unit path that is empty once normalized falls back to the source
;; file name, which is normalized the same way.
; RUN: sed 's|filename: "t.bpf.c", directory: "/dir"|filename: ".", directory: "."|' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=243275753012201307971201694595358692016
; RUN: sed -e 's|filename: "t.bpf.c", directory: "/dir"|filename: ".", directory: "."|' \
; RUN:     -e 's|^source_filename = "dir/t.bpf.c"|source_filename = "./dir/./t.bpf.c"|' %s \
; RUN:   | opt -mtriple=bpfel-unknown-unknown -passes=instrprof -S \
; RUN:   | FileCheck %s -DHASH=243275753012201307971201694595358692016

source_filename = "dir/t.bpf.c"

@__profn_ext = private constant [3 x i8] c"ext"
@__profn_loc = private constant [3 x i8] c"loc"
@__profn_wk = weak hidden constant [2 x i8] c"wk"
@__profn_odr = linkonce_odr hidden constant [3 x i8] c"odr"
@__profn_ae = linkonce_odr hidden constant [2 x i8] c"ae"

; CHECK: @__profc_ext = dso_local global [1 x i64]
; CHECK: @__profc_loc.__uniq.[[HASH]] = dso_local global [1 x i64]
; CHECK: @__profc_wk.__uniq.[[HASH]] = hidden global [1 x i64]
; CHECK: @__profc_odr.__uniq.[[HASH]] = hidden global [1 x i64]
; CHECK: @__profc_ae.__uniq.[[HASH]] = hidden global [1 x i64]

; X86: @__profc_ext = private global
; X86: @__profc_loc = private global
; X86: @__profc_wk = weak hidden global
; X86: @__profc_odr = linkonce_odr hidden global
; X86: @__profc_ae = linkonce_odr hidden global

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)

define void @ext() !dbg !4 {
  call void @llvm.instrprof.increment(ptr @__profn_ext, i64 0, i32 1, i32 0)
  ret void
}

define internal void @loc() !dbg !7 {
  call void @llvm.instrprof.increment(ptr @__profn_loc, i64 0, i32 1, i32 0)
  ret void
}

define weak void @wk() !dbg !8 {
  call void @llvm.instrprof.increment(ptr @__profn_wk, i64 0, i32 1, i32 0)
  ret void
}

define linkonce_odr void @odr() !dbg !9 {
  call void @llvm.instrprof.increment(ptr @__profn_odr, i64 0, i32 1, i32 0)
  ret void
}

;; A C99 inline definition, used in place of the external definition in
;; another translation unit.
define available_externally void @ae() !dbg !10 {
  call void @llvm.instrprof.increment(ptr @__profn_ae, i64 0, i32 1, i32 0)
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !2)
!1 = !DIFile(filename: "t.bpf.c", directory: "/dir")
!2 = !{}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "ext", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{null}
!7 = distinct !DISubprogram(name: "loc", scope: !1, file: !1, line: 2, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!8 = distinct !DISubprogram(name: "wk", scope: !1, file: !1, line: 3, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!9 = distinct !DISubprogram(name: "odr", scope: !1, file: !1, line: 4, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!10 = distinct !DISubprogram(name: "ae", scope: !1, file: !1, line: 5, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
