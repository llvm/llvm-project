; RUN: rm -rf %t && split-file %s %t
; RUN: opt -O2 -S %t/a.ll -o %t/a.opt.ll
; RUN: opt -O2 -S %t/b.ll -o %t/b.opt.ll
; RUN: llvm-link -S %t/a.opt.ll %t/b.opt.ll -o %t/ab.ll
; RUN: FileCheck %s --check-prefix=IR < %t/ab.ll
; RUN: llc -filetype=obj %t/ab.ll -o %t/ab.o
; RUN: llvm-objdump --no-print-imm-hex --no-show-raw-insn -dr %t/ab.o \
; RUN:   | FileCheck %s
; RUN: llvm-readelf -s %t/ab.o | FileCheck %s --check-prefix=SYM
;
; CO-RE relocation globals of separately compiled modules may have the same
; name, which encodes the type name, kind, offset and access string, but refer
; to different local type definitions, e.g., two 'struct t' with different
; members. Linking the modules must keep each relocation with its own type,
; so the name also has an id of the module.
;
; Source code:
;   // a.c
;   enum E { X = 1050 };
;   struct t { int a; int b; };
;   struct s1 { int x; };
;   unsigned long fa(struct t *p) {
;     return __builtin_preserve_enum_value(*(enum E *)X, 1)
;          + __builtin_preserve_access_index(p->b)
;          + __builtin_btf_type_id(*(struct s1 *)0, 0);
;   }
;   // b.c
;   enum E { Y = 1050 };
;   struct t { int c; int d; };
;   struct s2 { long y; };
;   unsigned long fb(struct t *p) {
;     return __builtin_preserve_enum_value(*(enum E *)Y, 1)
;          + __builtin_preserve_access_index(p->d)
;          + __builtin_btf_type_id(*(struct s2 *)0, 0);
;   }
; Compilation flag:
;   clang -target bpf -O2 -g -S -emit-llvm -Xclang -disable-llvm-passes a.c b.c
; The IR is simplified and the debug info is shortened.

; IR-DAG: @"llvm.E.[[A:[0-9A-F]+]]:11:1050$0" = external global i64, !llvm.preserve.access.index ![[#]]
; IR-DAG: @"llvm.t.[[A]]:0:4$0:1" = external global i64, !llvm.preserve.access.index ![[#]]
; IR-DAG: @"llvm.btf_type_id.[[A]].0$6" = external global i64, !llvm.preserve.access.index ![[#]]
; IR-DAG: @"llvm.E.[[B:[0-9A-F]+]]:11:1050$0" = external global i64, !llvm.preserve.access.index ![[#]]
; IR-DAG: @"llvm.t.[[B]]:0:4$0:1" = external global i64, !llvm.preserve.access.index ![[#]]
; IR-DAG: @"llvm.btf_type_id.[[B]].0$6" = external global i64, !llvm.preserve.access.index ![[#]]

; CHECK-LABEL: <fa>:
; CHECK-DAG: CO-RE <byte_off> [[[#]]] struct t::b (0:1)
; CHECK-DAG: CO-RE <enumval_value> [[[#]]] enum E::X = 1050
; CHECK-DAG: CO-RE <local_type_id> [[[#]]] struct s1
; CHECK-LABEL: <fb>:
; CHECK-DAG: CO-RE <byte_off> [[[#]]] struct t::d (0:1)
; CHECK-DAG: CO-RE <enumval_value> [[[#]]] enum E::Y = 1050
; CHECK-DAG: CO-RE <local_type_id> [[[#]]] struct s2

; SYM: Symbol table '.symtab'
; SYM-NOT: llvm.

;--- a.ll
source_filename = "a.c"
target triple = "bpf"

%struct.t = type { i32, i32 }

@0 = private unnamed_addr constant [7 x i8] c"X:1050\00"

define dso_local i64 @fa(ptr %p) !dbg !4 {
  %e = call i64 @llvm.bpf.preserve.enum.value(i32 0, ptr @0, i64 1), !llvm.preserve.access.index !9
  %f = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.t) %p, i32 1, i32 1), !llvm.preserve.access.index !14
  %v = load i32, ptr %f, align 4
  %v64 = sext i32 %v to i64
  %id = call i64 @llvm.bpf.btf.type.id(i32 1, i64 0), !llvm.preserve.access.index !18
  %r1 = add i64 %e, %v64
  %r = add i64 %r1, %id
  ret i64 %r
}

declare i64 @llvm.bpf.preserve.enum.value(i32, ptr, i64)
declare ptr @llvm.preserve.struct.access.index.p0.p0(ptr, i32 immarg, i32 immarg)
declare i64 @llvm.bpf.btf.type.id(i32, i64)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "a.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "fa", scope: !1, file: !1, line: 4, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{!7, !8}
!7 = !DIBasicType(name: "unsigned long", size: 64, encoding: DW_ATE_unsigned)
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !14, size: 64)
!9 = !DICompositeType(tag: DW_TAG_enumeration_type, name: "E", file: !1, line: 1, baseType: !10, size: 32, elements: !11)
!10 = !DIBasicType(name: "unsigned int", size: 32, encoding: DW_ATE_unsigned)
!11 = !{!12}
!12 = !DIEnumerator(name: "X", value: 1050)
!13 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!14 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t", file: !1, line: 2, size: 64, elements: !15)
!15 = !{!16, !17}
!16 = !DIDerivedType(tag: DW_TAG_member, name: "a", scope: !14, file: !1, line: 2, baseType: !13, size: 32)
!17 = !DIDerivedType(tag: DW_TAG_member, name: "b", scope: !14, file: !1, line: 2, baseType: !13, size: 32, offset: 32)
!18 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "s1", file: !1, line: 3, size: 32, elements: !19)
!19 = !{!20}
!20 = !DIDerivedType(tag: DW_TAG_member, name: "x", scope: !18, file: !1, line: 3, baseType: !13, size: 32)

;--- b.ll
source_filename = "b.c"
target triple = "bpf"

%struct.t = type { i32, i32 }

@0 = private unnamed_addr constant [7 x i8] c"Y:1050\00"

define dso_local i64 @fb(ptr %p) !dbg !4 {
  %e = call i64 @llvm.bpf.preserve.enum.value(i32 0, ptr @0, i64 1), !llvm.preserve.access.index !9
  %f = call ptr @llvm.preserve.struct.access.index.p0.p0(ptr elementtype(%struct.t) %p, i32 1, i32 1), !llvm.preserve.access.index !14
  %v = load i32, ptr %f, align 4
  %v64 = sext i32 %v to i64
  %id = call i64 @llvm.bpf.btf.type.id(i32 1, i64 0), !llvm.preserve.access.index !18
  %r1 = add i64 %e, %v64
  %r = add i64 %r1, %id
  ret i64 %r
}

declare i64 @llvm.bpf.preserve.enum.value(i32, ptr, i64)
declare ptr @llvm.preserve.struct.access.index.p0.p0(ptr, i32 immarg, i32 immarg)
declare i64 @llvm.bpf.btf.type.id(i32, i64)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "b.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "fb", scope: !1, file: !1, line: 4, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{!7, !8}
!7 = !DIBasicType(name: "unsigned long", size: 64, encoding: DW_ATE_unsigned)
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !14, size: 64)
!9 = !DICompositeType(tag: DW_TAG_enumeration_type, name: "E", file: !1, line: 1, baseType: !10, size: 32, elements: !11)
!10 = !DIBasicType(name: "unsigned int", size: 32, encoding: DW_ATE_unsigned)
!11 = !{!12}
!12 = !DIEnumerator(name: "Y", value: 1050)
!13 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!14 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t", file: !1, line: 2, size: 64, elements: !15)
!15 = !{!16, !17}
!16 = !DIDerivedType(tag: DW_TAG_member, name: "c", scope: !14, file: !1, line: 2, baseType: !13, size: 32)
!17 = !DIDerivedType(tag: DW_TAG_member, name: "d", scope: !14, file: !1, line: 2, baseType: !13, size: 32, offset: 32)
!18 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "s2", file: !1, line: 3, size: 64, elements: !19)
!19 = !{!20}
!20 = !DIDerivedType(tag: DW_TAG_member, name: "y", scope: !18, file: !1, line: 3, baseType: !21, size: 64)
!21 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
