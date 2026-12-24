; RUN: llc < %s -filetype=obj | llvm-readobj - --codeview | \
; RUN:   FileCheck %s --implicit-check-not=UDTName:

; Check that DW_TAG_template_alias is handled the same way as DW_TAG_typedef.

; C++ source to regenerate:
; $ cat a.cpp
; template <class> struct A { int m; };
; struct Fwd;
;
; template <class T> using Alias = A<T>;
; template <class> using IntAlias = int;
; template <class> using FwdAlias = Fwd;
; using Typedef = Alias<short>;
; template <class> using Chain = Typedef;
; namespace ns { template <class T> using Alias = A<T>; }
; struct S {
;   template <class T> using Alias = A<T>;
;   using Typedef = Alias<long>;
;   Alias<long> m;
; };
;
; Alias<int> Var;
; Alias<int> *Ptr;
; IntAlias<int> Int;
; FwdAlias<int> *FwdPtr;
; Chain<int> Chained;
; ns::Alias<char> Namespaced;
; S Nested;
; Alias<float> f(Alias<float> Param) { return Param; }
; $ clang -cc1 -triple x86_64-windows -gcodeview -debug-info-kind=limited \
;     -gtemplate-alias -fdebug-compilation-dir=. -emit-llvm -o - a.cpp

; Template aliases are looked through when lowering types.
; CHECK:      CodeViewTypes [
; CHECK:      Struct ([[FLOAT_FWD:0x[0-9A-F]+]]) {
; CHECK:        ForwardReference (0x80)
; CHECK:        Name: A<float>{{$}}
; CHECK:      ArgList ({{.*}}) {
; CHECK:        ArgType: A<float> ([[FLOAT_FWD]])
; CHECK:      Procedure ({{.*}}) {
; CHECK:        ReturnType: A<float> ([[FLOAT_FWD]])
; CHECK:      Struct ([[FLOAT:0x[0-9A-F]+]]) {
; CHECK:        SizeOf: 4
; CHECK-NEXT:   Name: A<float>{{$}}
; CHECK:      Struct ([[INT_FWD:0x[0-9A-F]+]]) {
; CHECK:        ForwardReference (0x80)
; CHECK:        Name: A<int>{{$}}
; CHECK:      Struct ([[INT:0x[0-9A-F]+]]) {
; CHECK:        SizeOf: 4
; CHECK-NEXT:   Name: A<int>{{$}}
; CHECK:      Pointer ([[INT_PTR:0x[0-9A-F]+]]) {
; CHECK:        PointeeType: A<int> ([[INT_FWD]])
; CHECK:      Struct ([[FWD:0x[0-9A-F]+]]) {
; CHECK:        ForwardReference (0x80)
; CHECK:        Name: Fwd{{$}}
; CHECK:      Pointer ([[FWD_PTR:0x[0-9A-F]+]]) {
; CHECK:        PointeeType: Fwd ([[FWD]])
; CHECK:      Struct ([[SHORT_FWD:0x[0-9A-F]+]]) {
; CHECK:        ForwardReference (0x80)
; CHECK:        Name: A<short>{{$}}
; CHECK:      Struct ([[SHORT:0x[0-9A-F]+]]) {
; CHECK:        SizeOf: 4
; CHECK-NEXT:   Name: A<short>{{$}}
; CHECK:      Struct ([[CHAR_FWD:0x[0-9A-F]+]]) {
; CHECK:        ForwardReference (0x80)
; CHECK:        Name: A<char>{{$}}
; CHECK:      Struct ([[CHAR:0x[0-9A-F]+]]) {
; CHECK:        SizeOf: 4
; CHECK-NEXT:   Name: A<char>{{$}}
; CHECK:      Struct ([[S_FWD:0x[0-9A-F]+]]) {
; CHECK:        ForwardReference (0x80)
; CHECK:        Name: S{{$}}
; CHECK:      Struct ([[LONG_FWD:0x[0-9A-F]+]]) {
; CHECK:        ForwardReference (0x80)
; CHECK:        Name: A<long>{{$}}
; CHECK:      DataMember {
; CHECK:        Type: A<long> ([[LONG_FWD]])
; CHECK:        Name: m
; CHECK:      NestedType {
; CHECK:        Type: A<long> ([[LONG_FWD]])
; CHECK-NEXT:   Name: Typedef
; CHECK:      Struct ([[S:0x[0-9A-F]+]]) {
; CHECK:        SizeOf: 4
; CHECK-NEXT:   Name: S{{$}}
; CHECK:      Struct ([[LONG:0x[0-9A-F]+]]) {
; CHECK:        SizeOf: 4
; CHECK-NEXT:   Name: A<long>{{$}}

; Variables refer to the complete type, not to the forward declaration.
; CHECK:      CodeViewDebugInfo [
; CHECK:      LocalSym {
; CHECK:        Type: A<float> ([[FLOAT]])
; CHECK:        VarName: Param
; CHECK:      GlobalData {
; CHECK:        Type: A<int> ([[INT]])
; CHECK-NEXT:   DisplayName: Var
; CHECK:      GlobalData {
; CHECK:        Type: A<int>* ([[INT_PTR]])
; CHECK-NEXT:   DisplayName: Ptr
; CHECK:      GlobalData {
; CHECK:        Type: int (0x74)
; CHECK-NEXT:   DisplayName: Int
; CHECK:      GlobalData {
; CHECK:        Type: Fwd* ([[FWD_PTR]])
; CHECK-NEXT:   DisplayName: FwdPtr
; CHECK:      GlobalData {
; CHECK:        Type: A<short> ([[SHORT]])
; CHECK-NEXT:   DisplayName: Chained
; CHECK:      GlobalData {
; CHECK:        Type: A<char> ([[CHAR]])
; CHECK-NEXT:   DisplayName: Namespaced
; CHECK:      GlobalData {
; CHECK:        Type: S ([[S]])
; CHECK-NEXT:   DisplayName: Nested

; Each alias gets its own S_UDT, unless it is scoped to a class, or names an
; incomplete type. The RUN line rejects any S_UDT which is not listed here.
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<float> ([[FLOAT]])
; CHECK-NEXT: UDTName: Alias<float>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<float> ([[FLOAT]])
; CHECK-NEXT: UDTName: A<float>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<int> ([[INT]])
; CHECK-NEXT: UDTName: Alias<int>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<int> ([[INT]])
; CHECK-NEXT: UDTName: A<int>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: int (0x74)
; CHECK-NEXT: UDTName: IntAlias<int>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<short> ([[SHORT]])
; CHECK-NEXT: UDTName: Alias<short>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<short> ([[SHORT]])
; CHECK-NEXT: UDTName: Typedef{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<short> ([[SHORT]])
; CHECK-NEXT: UDTName: Chain<int>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<short> ([[SHORT]])
; CHECK-NEXT: UDTName: A<short>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<char> ([[CHAR]])
; CHECK-NEXT: UDTName: ns::Alias<char>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<char> ([[CHAR]])
; CHECK-NEXT: UDTName: A<char>{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: S ([[S]])
; CHECK-NEXT: UDTName: S{{$}}
; CHECK:      Kind: S_UDT (0x1108)
; CHECK-NEXT: Type: A<long> ([[LONG]])
; CHECK-NEXT: UDTName: A<long>{{$}}

; ModuleID = 'a.cpp'
source_filename = "a.cpp"
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-windows-msvc"

%struct.A = type { i32 }
%struct.A.0 = type { i32 }
%struct.A.1 = type { i32 }
%struct.S = type { %struct.A.2 }
%struct.A.2 = type { i32 }
%struct.A.3 = type { i32 }

@"?Var@@3U?$A@H@@A" = dso_local global %struct.A zeroinitializer, align 4, !dbg !0
@"?Ptr@@3PEAU?$A@H@@EA" = dso_local global ptr null, align 8, !dbg !5
@"?Int@@3HA" = dso_local global i32 0, align 4, !dbg !18
@"?FwdPtr@@3PEAUFwd@@EA" = dso_local global ptr null, align 8, !dbg !21
@"?Chained@@3U?$A@F@@A" = dso_local global %struct.A.0 zeroinitializer, align 4, !dbg !26
@"?Namespaced@@3U?$A@D@@A" = dso_local global %struct.A.1 zeroinitializer, align 4, !dbg !39
@"?Nested@@3US@@A" = dso_local global %struct.S zeroinitializer, align 4, !dbg !51

; Function Attrs: mustprogress noinline nounwind optnone
define dso_local i32 @"?f@@YA?AU?$A@M@@U1@@Z"(i32 %Param.coerce) #0 !dbg !70 {
entry:
  %retval = alloca %struct.A.3, align 4
  %Param = alloca %struct.A.3, align 4
  %coerce.dive = getelementptr inbounds nuw i8, ptr %Param, i64 0
  store i32 %Param.coerce, ptr %coerce.dive, align 4
    #dbg_declare(ptr %Param, !83, !DIExpression(), !84)
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %retval, ptr align 4 %Param, i64 4, i1 false), !dbg !85
  %coerce.dive1 = getelementptr inbounds nuw i8, ptr %retval, i64 0, !dbg !86
  %0 = load i32, ptr %coerce.dive1, align 4, !dbg !86
  ret i32 %0, !dbg !86
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i64, i1 immarg) #1

attributes #0 = { mustprogress noinline nounwind optnone "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-features"="+cx8,+mmx,+sse,+sse2,+x87" }
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!66, !67, !68}

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "Var", linkageName: "?Var@@3U?$A@H@@A", scope: !2, file: !7, line: 16, type: !9, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !3, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !4, splitDebugInlining: false, nameTableKind: None)
!3 = !DIFile(filename: "<stdin>", directory: ".", checksumkind: CSK_MD5, checksum: "c16916ecdf0dcd471a5eac6919f025b8")
!4 = !{!0, !5, !18, !21, !26, !39, !51}
!5 = !DIGlobalVariableExpression(var: !6, expr: !DIExpression())
!6 = distinct !DIGlobalVariable(name: "Ptr", linkageName: "?Ptr@@3PEAU?$A@H@@EA", scope: !2, file: !7, line: 17, type: !8, isLocal: false, isDefinition: true)
!7 = !DIFile(filename: "a.cpp", directory: ".", checksumkind: CSK_MD5, checksum: "c16916ecdf0dcd471a5eac6919f025b8")
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !9, size: 64)
!9 = !DIDerivedType(tag: DW_TAG_template_alias, name: "Alias<int>", file: !7, line: 4, baseType: !10, extraData: !16)
!10 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A<int>", file: !7, line: 1, size: 32, flags: DIFlagTypePassByValue, elements: !11, templateParams: !14, identifier: ".?AU?$A@H@@")
!11 = !{!12}
!12 = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: !10, file: !7, line: 1, baseType: !13, size: 32)
!13 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!14 = !{!15}
!15 = !DITemplateTypeParameter(type: !13)
!16 = !{!17}
!17 = !DITemplateTypeParameter(name: "T", type: !13)
!18 = !DIGlobalVariableExpression(var: !19, expr: !DIExpression())
!19 = distinct !DIGlobalVariable(name: "Int", linkageName: "?Int@@3HA", scope: !2, file: !7, line: 18, type: !20, isLocal: false, isDefinition: true)
!20 = !DIDerivedType(tag: DW_TAG_template_alias, name: "IntAlias<int>", file: !7, line: 5, baseType: !13, extraData: !14)
!21 = !DIGlobalVariableExpression(var: !22, expr: !DIExpression())
!22 = distinct !DIGlobalVariable(name: "FwdPtr", linkageName: "?FwdPtr@@3PEAUFwd@@EA", scope: !2, file: !7, line: 19, type: !23, isLocal: false, isDefinition: true)
!23 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !24, size: 64)
!24 = !DIDerivedType(tag: DW_TAG_template_alias, name: "FwdAlias<int>", file: !7, line: 6, baseType: !25, extraData: !14)
!25 = !DICompositeType(tag: DW_TAG_structure_type, name: "Fwd", file: !7, line: 2, flags: DIFlagFwdDecl | DIFlagNonTrivial, identifier: ".?AUFwd@@")
!26 = !DIGlobalVariableExpression(var: !27, expr: !DIExpression())
!27 = distinct !DIGlobalVariable(name: "Chained", linkageName: "?Chained@@3U?$A@F@@A", scope: !2, file: !7, line: 20, type: !28, isLocal: false, isDefinition: true)
!28 = !DIDerivedType(tag: DW_TAG_template_alias, name: "Chain<int>", file: !7, line: 8, baseType: !29, extraData: !14)
!29 = !DIDerivedType(tag: DW_TAG_typedef, name: "Typedef", file: !7, line: 7, baseType: !30)
!30 = !DIDerivedType(tag: DW_TAG_template_alias, name: "Alias<short>", file: !7, line: 4, baseType: !31, extraData: !37)
!31 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A<short>", file: !7, line: 1, size: 32, flags: DIFlagTypePassByValue, elements: !32, templateParams: !34, identifier: ".?AU?$A@F@@")
!32 = !{!33}
!33 = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: !31, file: !7, line: 1, baseType: !13, size: 32)
!34 = !{!35}
!35 = !DITemplateTypeParameter(type: !36)
!36 = !DIBasicType(name: "short", size: 16, encoding: DW_ATE_signed)
!37 = !{!38}
!38 = !DITemplateTypeParameter(name: "T", type: !36)
!39 = !DIGlobalVariableExpression(var: !40, expr: !DIExpression())
!40 = distinct !DIGlobalVariable(name: "Namespaced", linkageName: "?Namespaced@@3U?$A@D@@A", scope: !2, file: !7, line: 21, type: !41, isLocal: false, isDefinition: true)
!41 = !DIDerivedType(tag: DW_TAG_template_alias, name: "Alias<char>", scope: !42, file: !7, line: 9, baseType: !43, extraData: !49)
!42 = !DINamespace(name: "ns", scope: null)
!43 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A<char>", file: !7, line: 1, size: 32, flags: DIFlagTypePassByValue, elements: !44, templateParams: !46, identifier: ".?AU?$A@D@@")
!44 = !{!45}
!45 = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: !43, file: !7, line: 1, baseType: !13, size: 32)
!46 = !{!47}
!47 = !DITemplateTypeParameter(type: !48)
!48 = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed_char)
!49 = !{!50}
!50 = !DITemplateTypeParameter(name: "T", type: !48)
!51 = !DIGlobalVariableExpression(var: !52, expr: !DIExpression())
!52 = distinct !DIGlobalVariable(name: "Nested", linkageName: "?Nested@@3US@@A", scope: !2, file: !7, line: 22, type: !53, isLocal: false, isDefinition: true)
!53 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "S", file: !7, line: 10, size: 32, flags: DIFlagTypePassByValue, elements: !54, identifier: ".?AUS@@")
!54 = !{!55, !65}
!55 = !DIDerivedType(tag: DW_TAG_typedef, name: "Typedef", scope: !53, file: !7, line: 12, baseType: !56)
!56 = !DIDerivedType(tag: DW_TAG_template_alias, name: "Alias<long>", scope: !53, file: !7, line: 11, baseType: !57, extraData: !63)
!57 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A<long>", file: !7, line: 1, size: 32, flags: DIFlagTypePassByValue, elements: !58, templateParams: !60, identifier: ".?AU?$A@J@@")
!58 = !{!59}
!59 = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: !57, file: !7, line: 1, baseType: !13, size: 32)
!60 = !{!61}
!61 = !DITemplateTypeParameter(type: !62)
!62 = !DIBasicType(name: "long", size: 32, encoding: DW_ATE_signed)
!63 = !{!64}
!64 = !DITemplateTypeParameter(name: "T", type: !62)
!65 = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: !53, file: !7, line: 13, baseType: !56, size: 32)
!66 = !{i32 2, !"CodeView", i32 1}
!67 = !{i32 2, !"Debug Info Version", i32 3}
!68 = !{i32 1, !"MaxTLSAlign", i32 65536}
!70 = distinct !DISubprogram(name: "f", linkageName: "?f@@YA?AU?$A@M@@U1@@Z", scope: !7, file: !7, line: 23, type: !71, scopeLine: 23, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !2, retainedNodes: !82)
!71 = !DISubroutineType(types: !72)
!72 = !{!73, !73}
!73 = !DIDerivedType(tag: DW_TAG_template_alias, name: "Alias<float>", file: !7, line: 4, baseType: !74, extraData: !80)
!74 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A<float>", file: !7, line: 1, size: 32, flags: DIFlagTypePassByValue, elements: !75, templateParams: !77, identifier: ".?AU?$A@M@@")
!75 = !{!76}
!76 = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: !74, file: !7, line: 1, baseType: !13, size: 32)
!77 = !{!78}
!78 = !DITemplateTypeParameter(type: !79)
!79 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!80 = !{!81}
!81 = !DITemplateTypeParameter(name: "T", type: !79)
!82 = !{}
!83 = !DILocalVariable(name: "Param", arg: 1, scope: !70, file: !7, line: 23, type: !73)
!84 = !DILocation(line: 23, column: 29, scope: !70)
!85 = !DILocation(line: 23, column: 45, scope: !70)
!86 = !DILocation(line: 23, column: 38, scope: !70)
