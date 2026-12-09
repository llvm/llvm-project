; RUN: llc < %s -filetype=obj > %t.obj
; RUN: llvm-readobj --codeview %t.obj | FileCheck %s

; CHECK:      Modifier ([[CHAR_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: char (0x70)
; CHECK-NEXT:   Modifiers [ (0x1)
; CHECK-NEXT:     Const (0x1)
; CHECK-NEXT:   ]
; CHECK-NEXT: }
; CHECK:      Pointer ([[CHAR_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const char ([[CHAR_CONST]])

; CHECK:      Alias ([[GLOBAL_TYPEDEF:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: char (0x70)
; CHECK-NEXT:   Name: GlobalTypedef
; CHECK-NEXT: }
; CHECK:      Modifier ([[GLOBAL_TYPEDEF_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: GlobalTypedef ([[GLOBAL_TYPEDEF]])
; CHECK:      Pointer ([[GLOBAL_TYPEDEF_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const GlobalTypedef ([[GLOBAL_TYPEDEF_CONST]])

; CHECK:      Alias ([[GLOBAL_INNER:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: char (0x70)
; CHECK-NEXT:   Name: GlobalStruct::Inner
; CHECK-NEXT: }
; CHECK:      Modifier ([[GLOBAL_INNER_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: GlobalStruct::Inner ([[GLOBAL_INNER]])
; CHECK:      Pointer ([[GLOBAL_INNER_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const GlobalStruct::Inner ([[GLOBAL_INNER_CONST]])

; CHECK:      Struct ([[GLOBAL_STRUCT_FWD:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_STRUCTURE (0x1505)
; CHECK-NEXT:   MemberCount: 0
; CHECK-NEXT:   Properties [ (0x280)
; CHECK-NEXT:     ForwardReference (0x80)
; CHECK-NEXT:     HasUniqueName (0x200)
; CHECK-NEXT:   ]
; CHECK:        Name: GlobalStruct
; CHECK:      }
; CHECK:      FieldList ([[GLOBAL_FIELDS:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_FIELDLIST (0x1203)
; CHECK-NEXT:   NestedType {
; CHECK-NEXT:     TypeLeafKind: LF_NESTTYPE (0x1510)
; CHECK-NEXT:     Type: char (0x70)
; CHECK-NEXT:     Name: Inner
; CHECK-NEXT:   }
; CHECK-NEXT: }
; CHECK:      Struct ([[GLOBAL_STRUCT:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_STRUCTURE (0x1505)
; CHECK-NEXT:   MemberCount: 1
; CHECK-NEXT:   Properties [ (0x210)
; CHECK-NEXT:     ContainsNestedClass (0x10)
; CHECK-NEXT:     HasUniqueName (0x200)
; CHECK-NEXT:   ]
; CHECK-NEXT:   FieldList: <field list> ([[GLOBAL_FIELDS]])
; CHECK:        Name: GlobalStruct
; CHECK:      }

; CHECK:      Alias ([[NS1_TYPEDEF:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: char (0x70)
; CHECK-NEXT:   Name: ns1::Ns1Typedef
; CHECK-NEXT: }
; CHECK:      Modifier ([[NS1_TYPEDEF_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: ns1::Ns1Typedef ([[NS1_TYPEDEF]])
; CHECK:      Pointer ([[NS1_TYPEDEF_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const ns1::Ns1Typedef ([[NS1_TYPEDEF_CONST]])

; CHECK:      Alias ([[NS1_INNER:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: char (0x70)
; CHECK-NEXT:   Name: ns1::InNS1::Inner
; CHECK-NEXT: }
; CHECK:      Modifier ([[NS1_INNER_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: ns1::InNS1::Inner ([[NS1_INNER]])
; CHECK:      Pointer ([[NS1_INNER_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const ns1::InNS1::Inner ([[NS1_INNER_CONST]])

; CHECK:      Struct ([[NS1_INNS1_FWD:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_STRUCTURE (0x1505)
; CHECK-NEXT:   MemberCount: 0
; CHECK-NEXT:   Properties [ (0x280)
; CHECK-NEXT:     ForwardReference (0x80)
; CHECK-NEXT:     HasUniqueName (0x200)
; CHECK-NEXT:   ]
; CHECK:        Name: ns1::InNS1
; CHECK:      }
; CHECK:      Struct ([[NS1_INNS1:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_STRUCTURE (0x1505)
; CHECK-NEXT:   MemberCount: 1
; CHECK-NEXT:   Properties [ (0x210)
; CHECK-NEXT:     ContainsNestedClass (0x10)
; CHECK-NEXT:     HasUniqueName (0x200)
; CHECK-NEXT:   ]
; CHECK-NEXT:   FieldList: <field list> (0x{{[0-9A-F]+}})
; CHECK:        Name: ns1::InNS1
; CHECK:      }

; CHECK:      Alias ([[NS2_TYPEDEF:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: char (0x70)
; CHECK-NEXT:   Name: ns1::ns2::Ns2Typedef
; CHECK-NEXT: }
; CHECK:      Modifier ([[NS2_TYPEDEF_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: ns1::ns2::Ns2Typedef ([[NS2_TYPEDEF]])
; CHECK:      Pointer ([[NS2_TYPEDEF_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const ns1::ns2::Ns2Typedef ([[NS2_TYPEDEF_CONST]])

; CHECK:      Alias ([[NS2_INNER:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: char (0x70)
; CHECK-NEXT:   Name: ns1::ns2::InNS2::Inner
; CHECK-NEXT: }
; CHECK:      Modifier ([[NS2_INNER_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: ns1::ns2::InNS2::Inner ([[NS2_INNER]])
; CHECK:      Pointer ([[NS2_INNER_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const ns1::ns2::InNS2::Inner ([[NS2_INNER_CONST]])

; CHECK:      Struct ([[NS2_INNS2_FWD:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_STRUCTURE (0x1505)
; CHECK-NEXT:   MemberCount: 0
; CHECK-NEXT:   Properties [ (0x280)
; CHECK-NEXT:     ForwardReference (0x80)
; CHECK-NEXT:     HasUniqueName (0x200)
; CHECK-NEXT:   ]
; CHECK:        Name: ns1::ns2::InNS2
; CHECK:      }
; CHECK:      Struct ([[NS2_INNS2:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_STRUCTURE (0x1505)
; CHECK-NEXT:   MemberCount: 1
; CHECK-NEXT:   Properties [ (0x210)
; CHECK-NEXT:     ContainsNestedClass (0x10)
; CHECK-NEXT:     HasUniqueName (0x200)
; CHECK-NEXT:   ]
; CHECK-NEXT:   FieldList: <field list> (0x{{[0-9A-F]+}})
; CHECK:        Name: ns1::ns2::InNS2
; CHECK:      }

; CHECK:      Alias ([[NS1_CHAINED:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: ns1::ns2::InNS2::Inner ([[NS2_INNER]])
; CHECK-NEXT:   Name: ns1::Chained
; CHECK-NEXT: }
; CHECK:      Modifier ([[NS1_CHAINED_CONST:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_MODIFIER (0x1001)
; CHECK-NEXT:   ModifiedType: ns1::Chained ([[NS1_CHAINED]])
; CHECK:      Pointer ([[NS1_CHAINED_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: const ns1::Chained ([[NS1_CHAINED_CONST]])

; CHECK:      Alias ([[GLOBAL_STRUCT_TYPEDEF:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: GlobalStruct ([[GLOBAL_STRUCT_FWD]])
; CHECK-NEXT:   Name: GlobalStructTypedef
; CHECK-NEXT: }
; CHECK:      Alias ([[NS1_STRUCT_TYPEDEF:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; CHECK-NEXT:   UnderlyingType: ns1::InNS1 ([[NS1_INNS1_FWD]])
; CHECK-NEXT:   Name: ns1::Ns1StructTypedef
; CHECK-NEXT: }
; CHECK:      Pointer ([[NS1_PTR:0x[0-9A-F]+]]) {
; CHECK-NEXT:   TypeLeafKind: LF_POINTER (0x1002)
; CHECK-NEXT:   PointeeType: ns1::InNS1 ([[NS1_INNS1_FWD]])

; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const char* ([[CHAR_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: basic
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const GlobalTypedef* ([[GLOBAL_TYPEDEF_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: g_t
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const GlobalStruct::Inner* ([[GLOBAL_INNER_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: g_s_i
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const ns1::Ns1Typedef* ([[NS1_TYPEDEF_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: ns1_t
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const ns1::InNS1::Inner* ([[NS1_INNER_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: ns1_s_i
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const ns1::ns2::Ns2Typedef* ([[NS2_TYPEDEF_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: ns2_t
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const ns1::ns2::InNS2::Inner* ([[NS2_INNER_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: ns2_s_i
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: const ns1::Chained* ([[NS1_CHAINED_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: chained
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: GlobalStructTypedef ([[GLOBAL_STRUCT_TYPEDEF]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: g_s
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: ns1::Ns1StructTypedef ([[NS1_STRUCT_TYPEDEF]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: ns1_s
; CHECK-NEXT: }

; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: ns1::ns2::InNS2 ([[NS2_INNS2]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: ns2_s
; CHECK-NEXT: }
; CHECK:      LocalSym {
; CHECK-NEXT:   Kind: S_LOCAL (0x113E)
; CHECK-NEXT:   Type: ns1::InNS1* ([[NS1_PTR]])
; CHECK-NEXT:   Flags [ (0x0)
; CHECK-NEXT:   ]
; CHECK-NEXT:   VarName: ns1_p
; CHECK-NEXT: }

; CHECK:      UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: char (0x70)
; CHECK-NEXT:   UDTName: GlobalTypedef
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: GlobalStruct ([[GLOBAL_STRUCT]])
; CHECK-NEXT:   UDTName: GlobalStruct
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: char (0x70)
; CHECK-NEXT:   UDTName: ns1::Ns1Typedef
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: ns1::InNS1 ([[NS1_INNS1]])
; CHECK-NEXT:   UDTName: ns1::InNS1
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: char (0x70)
; CHECK-NEXT:   UDTName: ns1::ns2::Ns2Typedef
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: ns1::ns2::InNS2 ([[NS2_INNS2]])
; CHECK-NEXT:   UDTName: ns1::ns2::InNS2
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: ns1::ns2::InNS2::Inner ([[NS2_INNER]])
; CHECK-NEXT:   UDTName: ns1::Chained
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: GlobalStruct ([[GLOBAL_STRUCT]])
; CHECK-NEXT:   UDTName: GlobalStructTypedef
; CHECK-NEXT: }
; CHECK-NEXT: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: ns1::InNS1 ([[NS1_INNS1]])
; CHECK-NEXT:   UDTName: ns1::Ns1StructTypedef
; CHECK-NEXT: }

; Typedefs from records should not get an S_UDT.
; CHECK-NOT:  UDTName: GlobalStruct::Inner
; CHECK-NOT:  UDTName: ns1::InNS1::Inner
; CHECK-NOT:  UDTName: ns1::ns2::InNS2::Inner
; CHECK:      SubSectionType: FileChecksums (0xF4)


; C++ to regenerate:
; $ clang -g -gcodeview -m64 -S -emit-llvm main.cpp
; $ cat main.cpp
; using GlobalTypedef = char;
; struct GlobalStruct {
;   using Inner = char;
; };
; using GlobalStructTypedef = GlobalStruct;
;
; namespace ns1 {
; using Ns1Typedef = char;
; struct InNS1 {
;   using Inner = char;
; };
; namespace ns2 {
; using Ns2Typedef = char;
; struct InNS2 {
;   using Inner = char;
; };
; } // namespace ns2
; using Chained = ns2::InNS2::Inner;
; using Ns1StructTypedef = InNS1;
; } // namespace ns1
;
; int main() {
;   const char *basic = nullptr;
;   const GlobalTypedef *g_t = nullptr;
;   const GlobalStruct::Inner *g_s_i = nullptr;
;   const ns1::Ns1Typedef *ns1_t = nullptr;
;   const ns1::InNS1::Inner *ns1_s_i = nullptr;
;   const ns1::ns2::Ns2Typedef *ns2_t = nullptr;
;   const ns1::ns2::InNS2::Inner *ns2_s_i = nullptr;
;   const ns1::Chained *chained = nullptr;
;
;   GlobalStructTypedef g_s{};
;   ns1::Ns1StructTypedef ns1_s{};
;   ns1::ns2::InNS2 ns2_s{};
;
;   ns1::InNS1 *ns1_p = &ns1_s;
;
;   return 0;
; }

source_filename = "main.cpp"
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc19.52.37029"

%struct.GlobalStruct = type { i8 }
%"struct.ns1::InNS1" = type { i8 }
%"struct.ns1::ns2::InNS2" = type { i8 }

@__const.main.g_s = private unnamed_addr constant %struct.GlobalStruct {i8 0}, align 1
@__const.main.ns1_s = private unnamed_addr constant %"struct.ns1::InNS1" {i8 0}, align 1
@__const.main.ns2_s = private unnamed_addr constant %"struct.ns1::ns2::InNS2" {i8 0}, align 1

define dso_local noundef i32 @main() #0 !dbg !8 {
entry:
  %retval = alloca i32, align 4
  %basic = alloca ptr, align 8
  %g_t = alloca ptr, align 8
  %g_s_i = alloca ptr, align 8
  %ns1_t = alloca ptr, align 8
  %ns1_s_i = alloca ptr, align 8
  %ns2_t = alloca ptr, align 8
  %ns2_s_i = alloca ptr, align 8
  %chained = alloca ptr, align 8
  %g_s = alloca %struct.GlobalStruct, align 1
  %ns1_s = alloca %"struct.ns1::InNS1", align 1
  %ns2_s = alloca %"struct.ns1::ns2::InNS2", align 1
  %ns1_p = alloca ptr, align 8
  store i32 0, ptr %retval, align 4
    #dbg_declare(ptr %basic, !13, !DIExpression(), !17)
  store ptr null, ptr %basic, align 8, !dbg !17
    #dbg_declare(ptr %g_t, !18, !DIExpression(), !22)
  store ptr null, ptr %g_t, align 8, !dbg !22
    #dbg_declare(ptr %g_s_i, !23, !DIExpression(), !29)
  store ptr null, ptr %g_s_i, align 8, !dbg !29
    #dbg_declare(ptr %ns1_t, !30, !DIExpression(), !35)
  store ptr null, ptr %ns1_t, align 8, !dbg !35
    #dbg_declare(ptr %ns1_s_i, !36, !DIExpression(), !42)
  store ptr null, ptr %ns1_s_i, align 8, !dbg !42
    #dbg_declare(ptr %ns2_t, !43, !DIExpression(), !48)
  store ptr null, ptr %ns2_t, align 8, !dbg !48
    #dbg_declare(ptr %ns2_s_i, !49, !DIExpression(), !55)
  store ptr null, ptr %ns2_s_i, align 8, !dbg !55
    #dbg_declare(ptr %chained, !56, !DIExpression(), !60)
  store ptr null, ptr %chained, align 8, !dbg !60
    #dbg_declare(ptr %g_s, !61, !DIExpression(), !63)
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %g_s, ptr align 1 @__const.main.g_s, i64 1, i1 false), !dbg !63
    #dbg_declare(ptr %ns1_s, !64, !DIExpression(), !66)
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %ns1_s, ptr align 1 @__const.main.ns1_s, i64 1, i1 false), !dbg !66
    #dbg_declare(ptr %ns2_s, !67, !DIExpression(), !68)
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %ns2_s, ptr align 1 @__const.main.ns2_s, i64 1, i1 false), !dbg !68
    #dbg_declare(ptr %ns1_p, !69, !DIExpression(), !71)
  store ptr %ns1_s, ptr %ns1_p, align 8, !dbg !71
  ret i32 0, !dbg !72
}

declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1

attributes #0 = { mustprogress noinline norecurse nounwind optnone uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4, !5, !6, !100}
!llvm.ident = !{!7}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "main.cpp", directory: "/tmp")
!2 = !{i32 2, !"CodeView", i32 1}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 8, !"PIC Level", i32 2}
!5 = !{i32 7, !"uwtable", i32 2}
!6 = !{i32 1, !"MaxTLSAlign", i32 65536}
!100 = !{i32 7, !"CodeViewAliasRecords", i32 1}
!7 = !{!"clang"}
!8 = distinct !DISubprogram(name: "main", scope: !1, file: !1, line: 22, type: !9, scopeLine: 22, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !12)
!9 = !DISubroutineType(types: !10)
!10 = !{!11}
!11 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!12 = !{}
!13 = !DILocalVariable(name: "basic", scope: !8, file: !1, line: 23, type: !14)
!14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !15, size: 64)
!15 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !16)
!16 = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed_char)
!17 = !DILocation(line: 23, scope: !8)
!18 = !DILocalVariable(name: "g_t", scope: !8, file: !1, line: 24, type: !19)
!19 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !20, size: 64)
!20 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !21)
!21 = !DIDerivedType(tag: DW_TAG_typedef, name: "GlobalTypedef", file: !1, line: 1, baseType: !16)
!22 = !DILocation(line: 24, scope: !8)
!23 = !DILocalVariable(name: "g_s_i", scope: !8, file: !1, line: 25, type: !24)
!24 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !25, size: 64)
!25 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !26)
!26 = !DIDerivedType(tag: DW_TAG_typedef, name: "Inner", scope: !27, file: !1, line: 3, baseType: !16)
!27 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "GlobalStruct", file: !1, line: 2, size: 8, flags: DIFlagTypePassByValue, elements: !28, identifier: ".?AUGlobalStruct@@")
!28 = !{!26}
!29 = !DILocation(line: 25, scope: !8)
!30 = !DILocalVariable(name: "ns1_t", scope: !8, file: !1, line: 26, type: !31)
!31 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !32, size: 64)
!32 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !33)
!33 = !DIDerivedType(tag: DW_TAG_typedef, name: "Ns1Typedef", scope: !34, file: !1, line: 8, baseType: !16)
!34 = !DINamespace(name: "ns1", scope: null)
!35 = !DILocation(line: 26, scope: !8)
!36 = !DILocalVariable(name: "ns1_s_i", scope: !8, file: !1, line: 27, type: !37)
!37 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !38, size: 64)
!38 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !39)
!39 = !DIDerivedType(tag: DW_TAG_typedef, name: "Inner", scope: !40, file: !1, line: 10, baseType: !16)
!40 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "InNS1", scope: !34, file: !1, line: 9, size: 8, flags: DIFlagTypePassByValue, elements: !41, identifier: ".?AUInNS1@ns1@@")
!41 = !{!39}
!42 = !DILocation(line: 27, scope: !8)
!43 = !DILocalVariable(name: "ns2_t", scope: !8, file: !1, line: 28, type: !44)
!44 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !45, size: 64)
!45 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !46)
!46 = !DIDerivedType(tag: DW_TAG_typedef, name: "Ns2Typedef", scope: !47, file: !1, line: 13, baseType: !16)
!47 = !DINamespace(name: "ns2", scope: !34)
!48 = !DILocation(line: 28, scope: !8)
!49 = !DILocalVariable(name: "ns2_s_i", scope: !8, file: !1, line: 29, type: !50)
!50 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !51, size: 64)
!51 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !52)
!52 = !DIDerivedType(tag: DW_TAG_typedef, name: "Inner", scope: !53, file: !1, line: 15, baseType: !16)
!53 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "InNS2", scope: !47, file: !1, line: 14, size: 8, flags: DIFlagTypePassByValue, elements: !54, identifier: ".?AUInNS2@ns2@ns1@@")
!54 = !{!52}
!55 = !DILocation(line: 29, scope: !8)
!56 = !DILocalVariable(name: "chained", scope: !8, file: !1, line: 30, type: !57)
!57 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !58, size: 64)
!58 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !59)
!59 = !DIDerivedType(tag: DW_TAG_typedef, name: "Chained", scope: !34, file: !1, line: 18, baseType: !52)
!60 = !DILocation(line: 30, scope: !8)
!61 = !DILocalVariable(name: "g_s", scope: !8, file: !1, line: 32, type: !62)
!62 = !DIDerivedType(tag: DW_TAG_typedef, name: "GlobalStructTypedef", file: !1, line: 5, baseType: !27)
!63 = !DILocation(line: 32, scope: !8)
!64 = !DILocalVariable(name: "ns1_s", scope: !8, file: !1, line: 33, type: !65)
!65 = !DIDerivedType(tag: DW_TAG_typedef, name: "Ns1StructTypedef", scope: !34, file: !1, line: 19, baseType: !40)
!66 = !DILocation(line: 33, scope: !8)
!67 = !DILocalVariable(name: "ns2_s", scope: !8, file: !1, line: 34, type: !53)
!68 = !DILocation(line: 34, scope: !8)
!69 = !DILocalVariable(name: "ns1_p", scope: !8, file: !1, line: 36, type: !70)
!70 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !40, size: 64)
!71 = !DILocation(line: 36, scope: !8)
!72 = !DILocation(line: 38, scope: !8)
