; RUN: llc -mtriple=bpfel -filetype=obj -o %t1 %s
; RUN: llvm-objcopy --dump-section='.BTF'=%t2 %t1
; RUN: %python %p/print_btf.py %t2 | FileCheck -check-prefixes=CHECK-BTF %s

; The enum base type is a typedef, which needs to be stripped to get
; the signedness and size of the enum.
; Source code:
;   typedef int s32;
;   typedef unsigned long long u64;
;   typedef long long s64;
;   enum E : s32 { A = -1 } e;
;   enum F : u64 { B = 0xffffffff00000001ULL } f;
;   enum G : s64 { C = -0x100000000LL } g;
; Compilation flag:
;   clang -target bpf -O2 -g -S -emit-llvm t.c

@e = dso_local local_unnamed_addr global i32 0, align 4, !dbg !0
@f = dso_local local_unnamed_addr global i64 0, align 8, !dbg !21
@g = dso_local local_unnamed_addr global i64 0, align 8, !dbg !23

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!25, !26}

; CHECK-BTF:      [1] ENUM 'E' encoding=SIGNED size=4 vlen=1
; CHECK-BTF-NEXT:         'A' val=-1
; CHECK-BTF:      [3] ENUM64 'F' encoding=UNSIGNED size=8 vlen=1
; CHECK-BTF-NEXT:         'B' val=18446744069414584321LL
; CHECK-BTF:      [5] ENUM64 'G' encoding=SIGNED size=8 vlen=1
; CHECK-BTF-NEXT:         'C' val=-4294967296LL

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "e", scope: !2, file: !3, line: 4, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C11, file: !3, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, enums: !4, globals: !20, splitDebugInlining: false, nameTableKind: None)
!3 = !DIFile(filename: "t.c", directory: "/tmp")
!4 = !{!5, !10, !15}
!5 = !DICompositeType(tag: DW_TAG_enumeration_type, name: "E", file: !3, line: 4, baseType: !6, size: 32, elements: !8)
!6 = !DIDerivedType(tag: DW_TAG_typedef, name: "s32", file: !3, line: 1, baseType: !7)
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!8 = !{!9}
!9 = !DIEnumerator(name: "A", value: -1)
!10 = !DICompositeType(tag: DW_TAG_enumeration_type, name: "F", file: !3, line: 5, baseType: !11, size: 64, elements: !13)
!11 = !DIDerivedType(tag: DW_TAG_typedef, name: "u64", file: !3, line: 2, baseType: !12)
!12 = !DIBasicType(name: "unsigned long long", size: 64, encoding: DW_ATE_unsigned)
!13 = !{!14}
!14 = !DIEnumerator(name: "B", value: 18446744069414584321, isUnsigned: true)
!15 = !DICompositeType(tag: DW_TAG_enumeration_type, name: "G", file: !3, line: 6, baseType: !16, size: 64, elements: !18)
!16 = !DIDerivedType(tag: DW_TAG_typedef, name: "s64", file: !3, line: 3, baseType: !17)
!17 = !DIBasicType(name: "long long", size: 64, encoding: DW_ATE_signed)
!18 = !{!19}
!19 = !DIEnumerator(name: "C", value: -4294967296)
!20 = !{!0, !21, !23}
!21 = !DIGlobalVariableExpression(var: !22, expr: !DIExpression())
!22 = distinct !DIGlobalVariable(name: "f", scope: !2, file: !3, line: 5, type: !10, isLocal: false, isDefinition: true)
!23 = !DIGlobalVariableExpression(var: !24, expr: !DIExpression())
!24 = distinct !DIGlobalVariable(name: "g", scope: !2, file: !3, line: 6, type: !15, isLocal: false, isDefinition: true)
!25 = !{i32 7, !"Dwarf Version", i32 5}
!26 = !{i32 2, !"Debug Info Version", i32 3}
