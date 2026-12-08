; RUN: llc < %s -filetype=obj | llvm-readobj --codeview - | FileCheck %s

; Namespaces and modules named by function-local imports, and the namespaces of
; imported variables, are described by an S_UNAMESPACE.
;
; C++ source, plus a function-local import of a module `Top` as a Swift or
; Clang modules frontend would describe it:
;
; namespace V { extern int v; }
; namespace L { int l(); }
; namespace M { namespace N { int m(); } }
; namespace K { int k(); }
; using V::v;
; __forceinline int h() { using namespace K; return 0; }
; int main() {
;   using namespace L;
;   { using namespace M::N; }
;   return h();
; }

; CHECK:      UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: V
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: L
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: N
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: M
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: K
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: Top
; CHECK-NEXT: }
; CHECK-NOT:  S_UNAMESPACE

target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define dso_local i32 @main() !dbg !20 {
  ret i32 0, !dbg !31
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!50, !51}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, imports: !2)
!1 = !DIFile(filename: "t.cpp", directory: "C:\\src")
!2 = !{!3}
!3 = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: !0, entity: !4, file: !1, line: 5)
!4 = !DIGlobalVariable(name: "v", linkageName: "?v@V@@3HA", scope: !5, file: !1, line: 1, type: !24, isLocal: false, isDefinition: false)
!5 = !DINamespace(name: "V", scope: null)
!6 = !DINamespace(name: "L", scope: null)
!7 = !DINamespace(name: "M", scope: null)
!8 = !DINamespace(name: "N", scope: !7)
!9 = !DINamespace(name: "K", scope: null)
!10 = !DIModule(scope: null, name: "Top")
!20 = distinct !DISubprogram(name: "main", scope: !1, file: !1, line: 7, type: !21, scopeLine: 7, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !25)
!21 = !DISubroutineType(types: !22)
!22 = !{!24}
!24 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!25 = !{!26, !27, !29}
!26 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !20, entity: !6, file: !1, line: 8)
!27 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !28, entity: !8, file: !1, line: 9)
!28 = distinct !DILexicalBlock(scope: !20, file: !1, line: 9, column: 3)
!29 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !20, entity: !10, file: !1)
!30 = distinct !DISubprogram(name: "h", linkageName: "?h@@YAHXZ", scope: !1, file: !1, line: 6, type: !21, scopeLine: 6, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !33)
!31 = !DILocation(line: 6, scope: !30, inlinedAt: !32)
!32 = distinct !DILocation(line: 10, scope: !20)
!33 = !{!34}
!34 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !30, entity: !9, file: !1, line: 6)
!50 = !{i32 2, !"CodeView", i32 1}
!51 = !{i32 2, !"Debug Info Version", i32 3}
