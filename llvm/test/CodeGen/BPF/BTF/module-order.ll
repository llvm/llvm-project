; RUN: opt -module-summary %s -o %t.a.bc
; RUN: sed 's/@a(/@b(/; s/name: "a"/name: "b"/' %s | opt -module-summary -o %t.b.bc
; RUN: llvm-lto2 run -opt-pipeline='default<O2>' -thinlto-threads=1 -save-temps %t.a.bc %t.b.bc \
; RUN:   -r=%t.a.bc,a,plx -r=%t.b.bc,b,plx -o %t.ab
; RUN: llvm-lto2 run -opt-pipeline='default<O2>' -thinlto-threads=1 -save-temps %t.b.bc %t.a.bc \
; RUN:   -r=%t.b.bc,b,plx -r=%t.a.bc,a,plx -o %t.ba
; RUN: llvm-dis %t.ab.1.4.opt.bc -o - | FileCheck %s
; RUN: cmp %t.ab.1.4.opt.bc %t.ba.2.4.opt.bc
; RUN: cmp %t.ab.2.4.opt.bc %t.ba.1.4.opt.bc
;
; Run both modules through the BPF optimization pipeline in one process.
; The type-ID relocation global and the passthrough call must be independent
; of which module ThinLTO processes first.
;
; CHECK: @"llvm.btf_type_id.{{[0-9A-Fa-f]+}}.0$7" = external global i64
; CHECK: call i64 @llvm.bpf.passthrough.i64.i64(

source_filename = "type-id.c"
target triple = "bpf"

define i64 @a() !dbg !4 {
  %id = call i64 @llvm.bpf.btf.type.id(i32 0, i64 1), !llvm.preserve.access.index !0, !dbg !6
  ret i64 %id, !dbg !6
}

declare i64 @llvm.bpf.btf.type.id(i32, i64)

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!1}

!0 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!1 = !{i32 2, !"Debug Info Version", i32 3}
!2 = distinct !DICompileUnit(language: DW_LANG_C11, file: !3, emissionKind: FullDebug)
!3 = !DIFile(filename: "type-id.c", directory: "")
!4 = distinct !DISubprogram(name: "a", scope: !3, file: !3, type: !5, spFlags: DISPFlagDefinition, unit: !2)
!5 = !DISubroutineType(types: !{!0})
!6 = !DILocation(line: 1, scope: !4)
