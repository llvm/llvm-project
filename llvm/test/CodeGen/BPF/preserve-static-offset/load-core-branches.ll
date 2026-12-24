; RUN: opt -O2 -mtriple=bpf-pc-linux %s | llc -mtriple=bpfel -filetype=obj -o %t
; RUN: llvm-objdump -dr --no-show-raw-insn %t | FileCheck %s
;
; Check that accesses to a type marked with both preserve_static_offset and
; preserve_access_index keep their CO-RE relocations, and that loads of
; same-sized fields in alternative branches are not merged into one load
; from the base pointer plus an offset set in each branch.
;
; Source:
;    #define __pai __attribute__((preserve_access_index))
;    #define __ctx __attribute__((preserve_static_offset))
;
;    struct foo {
;      unsigned long a;
;      unsigned long b;
;    } __pai __ctx;
;
;    unsigned long buz(struct foo *p) {
;      if (__builtin_preserve_field_info(p->b, 2))
;        return p->b;
;      return p->a;
;    }
;
; Compilation flag:
;   clang -cc1 -O2 -triple bpf -emit-llvm -disable-llvm-passes \
;         -debug-info-kind=limited -o - t.c

; CHECK-LABEL: <buz>:
; CHECK:         r2 = 0x1
; CHECK-NEXT:      CO-RE <field_exists> [{{[0-9]+}}] struct foo::b (0:1)
; CHECK-NEXT:    if w2 == 0x0 goto
; CHECK-NEXT:    r0 = *(u64 *)(r1 + 0x8)
; CHECK-NEXT:      CO-RE <byte_off> [{{[0-9]+}}] struct foo::b (0:1)
; CHECK-NEXT:    goto
; CHECK:         r0 = *(u64 *)(r1 + 0x0)
; CHECK-NEXT:      CO-RE <byte_off> [{{[0-9]+}}] struct foo::a (0:0)
; CHECK:         exit

target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "bpf"

%struct.foo = type { i64, i64 }

; Function Attrs: nounwind
define dso_local i64 @buz(ptr noundef %p) #0 !dbg !9 {
entry:
  %retval = alloca i64, align 8
  %p.addr = alloca ptr, align 8
  store ptr %p, ptr %p.addr, align 8, !tbaa !21
    #dbg_declare(ptr %p.addr, !20, !DIExpression(), !24)
  %0 = load ptr, ptr %p.addr, align 8, !dbg !25, !tbaa !21
  %1 = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.foo) %0, i32 1, i32 1), !dbg !27, !llvm.preserve.access.index !15
  %2 = call i32 @llvm.bpf.preserve.field.info.p0(ptr %1, i64 2), !dbg !28
  %tobool = icmp ne i32 %2, 0, !dbg !28
  br i1 %tobool, label %if.then, label %if.end, !dbg !28

if.then:                                          ; preds = %entry
  %3 = load ptr, ptr %p.addr, align 8, !dbg !29, !tbaa !21
  %4 = call ptr @llvm.preserve.static.offset(ptr %3), !dbg !30
  %5 = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.foo) %4, i32 1, i32 1), !dbg !30, !llvm.preserve.access.index !15
  %6 = load i64, ptr %5, align 8, !dbg !30, !tbaa !31
  store i64 %6, ptr %retval, align 8, !dbg !34
  br label %return, !dbg !34

if.end:                                           ; preds = %entry
  %7 = load ptr, ptr %p.addr, align 8, !dbg !35, !tbaa !21
  %8 = call ptr @llvm.preserve.static.offset(ptr %7), !dbg !36
  %9 = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.foo) %8, i32 0, i32 0), !dbg !36, !llvm.preserve.access.index !15
  %10 = load i64, ptr %9, align 8, !dbg !36, !tbaa !37
  store i64 %10, ptr %retval, align 8, !dbg !38
  br label %return, !dbg !38

return:                                           ; preds = %if.end, %if.then
  %11 = load i64, ptr %retval, align 8, !dbg !39
  ret i64 %11, !dbg !39
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(none)
declare ptr @llvm.preserve.struct.access.index.p0.p0(ptr, i32 immarg, i32 immarg) #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.bpf.preserve.field.info.p0(ptr, i64 immarg) #2

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare ptr @llvm.preserve.static.offset(ptr readnone) #3

attributes #0 = { nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(none) }
attributes #2 = { nounwind memory(none) }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!llvm.ident = !{!3}
!llvm.errno.tbaa = !{!4}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "<stdin>", directory: "/tmp")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{!"clang"}
!4 = !{!5, !6, i64 0}
!5 = !{!"__libc_errno", !6, i64 0}
!6 = !{!"int", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = distinct !DISubprogram(name: "buz", scope: !10, file: !10, line: 9, type: !11, scopeLine: 9, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !19)
!10 = !DIFile(filename: "lit.c", directory: "/tmp")
!11 = !DISubroutineType(types: !12)
!12 = !{!13, !14}
!13 = !DIBasicType(name: "unsigned long", size: 64, encoding: DW_ATE_unsigned)
!14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !15, size: 64)
!15 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "foo", file: !10, line: 4, size: 128, elements: !16)
!16 = !{!17, !18}
!17 = !DIDerivedType(tag: DW_TAG_member, name: "a", scope: !15, file: !10, line: 5, baseType: !13, size: 64)
!18 = !DIDerivedType(tag: DW_TAG_member, name: "b", scope: !15, file: !10, line: 6, baseType: !13, size: 64, offset: 64)
!19 = !{!20}
!20 = !DILocalVariable(name: "p", arg: 1, scope: !9, file: !10, line: 9, type: !14)
!21 = !{!22, !22, i64 0}
!22 = !{!"p1 _ZTS3foo", !23, i64 0}
!23 = !{!"any pointer", !7, i64 0}
!24 = !DILocation(line: 9, column: 31, scope: !9)
!25 = !DILocation(line: 10, column: 37, scope: !26)
!26 = distinct !DILexicalBlock(scope: !9, file: !10, line: 10, column: 7)
!27 = !DILocation(line: 10, column: 40, scope: !26)
!28 = !DILocation(line: 10, column: 7, scope: !26)
!29 = !DILocation(line: 11, column: 12, scope: !26)
!30 = !DILocation(line: 11, column: 15, scope: !26)
!31 = !{!32, !33, i64 8}
!32 = !{!"foo", !33, i64 0, !33, i64 8}
!33 = !{!"long", !7, i64 0}
!34 = !DILocation(line: 11, column: 5, scope: !26)
!35 = !DILocation(line: 12, column: 10, scope: !9)
!36 = !DILocation(line: 12, column: 13, scope: !9)
!37 = !{!32, !33, i64 0}
!38 = !DILocation(line: 12, column: 3, scope: !9)
!39 = !DILocation(line: 13, column: 1, scope: !9)
