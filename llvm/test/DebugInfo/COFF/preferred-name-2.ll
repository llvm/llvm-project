; RUN: llc < %s | FileCheck %s --check-prefix=ASM

; C++ source to regenerate:
; $ cat a.cpp
;
; template <class> struct A;
; template <class T> using X = A<T>;
; template <class> struct [[clang::preferred_name(X<int>)]] A { void f(); };
; template <> void A<int>::f() {}
;
; $ clang -cc1 -triple x86_64-windows -gcodeview -debug-info-kind=standalone \
;     -debugger-tuning=lldb -emit-llvm -o - a.cpp

; ASM:      .short 4423 # Record kind: S_GPROC32_ID
; ASM:      .long [[#FUNCID:]] # Function type index
; ASM:      .asciz "X<int>::f" # Function name
; ASM:      .short 4414 # Record kind: S_LOCAL
; ASM-NEXT: .long [[#THIS:]] # TypeIndex
; ASM:      .asciz "this"
; ASM:      .short 4360 # Record kind: S_UDT
; ASM-NEXT: .long [[#CLASS:]] # Type
; ASM-NEXT: .asciz "X<int>"
; ASM:      .short 4360 # Record kind: S_UDT
; ASM-NEXT: .long [[#CLASS]] # Type
; ASM-NEXT: .asciz "A<int>"
; ASM:      # Struct (0x[[#%X,CLASS]])
; ASM:      .asciz "A<int>" # Name
; ASM:      # MemberFuncId (0x[[#%X,FUNCID]])
; ASM:      .long 0x{{[0-9a-f]+}} # ClassType: A<int>
; ASM-NEXT: .long 0x{{[0-9a-f]+}} # FunctionType: void A<int>::()
; ASM-NEXT: .asciz "f" # Name
; ASM:      # Pointer (0x[[#%X,THIS]])
; ASM:      .long 0x{{[0-9a-f]+}} # PointeeType: A<int>

; ModuleID = 'a.cpp'
source_filename = "a.cpp"
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-windows-msvc"

; Function Attrs: mustprogress noinline nounwind optnone
define dso_local void @"?f@?$A@H@@QEAAXXZ"(ptr noundef nonnull align 1 dereferenceable(1) %this) #0 align 2 !dbg !7 {
entry:
  %this.addr = alloca ptr, align 8
  store ptr %this, ptr %this.addr, align 8
    #dbg_declare(ptr %this.addr, !22, !DIExpression(), !24)
  %this1 = load ptr, ptr %this.addr, align 8
  ret void, !dbg !25
}

attributes #0 = { mustprogress noinline nounwind optnone "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-features"="+cx8,+mmx,+sse,+sse2,+x87" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4, !5}
!llvm.ident = !{!6}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang version 24.0.0git (git@github.com:llvm/llvm-project.git 8f2d830d3bcf708a6daba1fd3bdc36f8768072b4)", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None, sysroot: "/")
!1 = !DIFile(filename: "/Users/mizvekov/work/llvm/debuginfo-preferred-name-scope/<stdin>", directory: "", checksumkind: CSK_MD5, checksum: "ef4018dfbce0d20ace92bd7835093713")
!2 = !{i32 2, !"CodeView", i32 1}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 2, !"debugger-tuning", !"lldb"}
!5 = !{i32 1, !"MaxTLSAlign", i32 65536}
!6 = !{!"clang version 24.0.0git (git@github.com:llvm/llvm-project.git 8f2d830d3bcf708a6daba1fd3bdc36f8768072b4)"}
!7 = distinct !DISubprogram(name: "f", linkageName: "?f@?$A@H@@QEAAXXZ", scope: !9, file: !8, line: 4, type: !13, scopeLine: 4, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, declaration: !12, retainedNodes: !21)
!8 = !DIFile(filename: "a.cpp", directory: "", checksumkind: CSK_MD5, checksum: "ef4018dfbce0d20ace92bd7835093713")
!9 = !DIDerivedType(tag: DW_TAG_template_alias, name: "X<int>", file: !8, line: 2, baseType: !10, extraData: !19)
!10 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A<int>", file: !8, line: 3, size: 8, flags: DIFlagTypePassByValue, elements: !11, templateParams: !16, identifier: ".?AU?$A@H@@")
!11 = !{!12}
!12 = !DISubprogram(name: "f", linkageName: "?f@?$A@H@@QEAAXXZ", scope: !10, file: !8, line: 4, type: !13, scopeLine: 4, flags: DIFlagPrototyped, spFlags: 0)
!13 = !DISubroutineType(types: !14)
!14 = !{null, !15}
!15 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !10, size: 64, flags: DIFlagArtificial | DIFlagObjectPointer)
!16 = !{!17}
!17 = !DITemplateTypeParameter(type: !18)
!18 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!19 = !{!20}
!20 = !DITemplateTypeParameter(name: "T", type: !18)
!21 = !{}
!22 = !DILocalVariable(name: "this", arg: 1, scope: !7, type: !23, flags: DIFlagArtificial | DIFlagObjectPointer)
!23 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !10, size: 64)
!24 = !DILocation(line: 0, scope: !7)
!25 = !DILocation(line: 4, column: 31, scope: !7)
