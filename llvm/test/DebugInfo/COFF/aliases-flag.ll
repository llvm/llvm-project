; Default case.
; RUN: sed -e 's/ALIAS_PLACEHOLDER//' \
; RUN:     -e 's/ALIAS_FLAG//' %s \
; RUN:   | llc -filetype=obj \
; RUN:   | llvm-readobj --codeview - \
; RUN:   | FileCheck -check-prefix=CHECK,OFF %s

; LLDB tuning without module flag.
; RUN: sed -e 's/TUNE_PLACEHOLDER/lldb/' \
; RUN:     -e 's/ALIAS_PLACEHOLDER//' \
; RUN:     -e 's/ALIAS_FLAG//' %s \
; RUN:   | llc -filetype=obj \
; RUN:   | llvm-readobj --codeview - \
; RUN:   | FileCheck -check-prefix=CHECK,ON %s

; Module flag (1) without debugger tuning.
; RUN: sed -e 's/ALIAS_PLACEHOLDER/!101 = !{i32 7, !"CodeViewAliasRecords", i32 1}/' \
; RUN:     -e 's/ALIAS_FLAG/, !101/' %s \
; RUN:   | llc -filetype=obj \
; RUN:   | llvm-readobj --codeview - \
; RUN:   | FileCheck -check-prefix=CHECK,ON %s

; Module flag (0) without debugger tuning.
; RUN: sed -e 's/ALIAS_PLACEHOLDER/!101 = !{i32 7, !"CodeViewAliasRecords", i32 0}/' \
; RUN:     -e 's/ALIAS_FLAG/, !101/' %s \
; RUN:   | llc -filetype=obj \
; RUN:   | llvm-readobj --codeview - \
; RUN:   | FileCheck -check-prefix=CHECK,OFF %s

; Module flag (0) and LLDB tuning. The flag should take precedence.
; RUN: sed -e 's/TUNE_PLACEHOLDER/lldb/' \
; RUN:     -e 's/ALIAS_PLACEHOLDER/!101 = !{i32 7, !"CodeViewAliasRecords", i32 0}/' \
; RUN:     -e 's/ALIAS_FLAG/, !101/' %s \
; RUN:   | llc -filetype=obj \
; RUN:   | llvm-readobj --codeview - \
; RUN:   | FileCheck -check-prefix=CHECK,OFF %s

; Module flag (1) and LLDB tuning.
; RUN: sed -e 's/TUNE_PLACEHOLDER/lldb/' \
; RUN:     -e 's/ALIAS_PLACEHOLDER/!101 = !{i32 7, !"CodeViewAliasRecords", i32 1}/' \
; RUN:     -e 's/ALIAS_FLAG/, !101/' %s \
; RUN:   | llc -filetype=obj \
; RUN:   | llvm-readobj --codeview - \
; RUN:   | FileCheck -check-prefix=CHECK,ON %s

; OFF-NOT: Alias
; OFF:      LocalSym {
; OFF-NEXT:   Kind: S_LOCAL (0x113E)
; OFF-NEXT:   Type: int
; OFF-NEXT:   Flags [ (0x0)
; OFF-NEXT:   ]
; OFF-NEXT:   VarName: i
; OFF-NEXT: }

; ON:      Alias ([[FOO:0x[0-9A-F]+]]) {
; ON-NEXT:   TypeLeafKind: LF_ALIAS (0x150A)
; ON-NEXT:   UnderlyingType: int
; ON-NEXT:   Name: Foo
; ON-NEXT: }

; ON:      LocalSym {
; ON-NEXT:   Kind: S_LOCAL (0x113E)
; ON-NEXT:   Type: Foo ([[FOO]])
; ON-NEXT:   Flags [ (0x0)
; ON-NEXT:   ]
; ON-NEXT:   VarName: i
; ON-NEXT: }

; CHECK: UDTSym {
; CHECK-NEXT:   Kind: S_UDT (0x1108)
; CHECK-NEXT:   Type: int
; CHECK-NEXT:   UDTName: Foo
; CHECK-NEXT: }

; C++ to regenerate:
; $ clang -g -gcodeview -m64 -S -emit-llvm main.cpp
; $ cat main.cpp
; using Foo = int;
; int main() {
;   Foo i = 1;
;   return i;
; }

source_filename = "main.cpp"
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc19.52.37029"

define dso_local noundef i32 @main() #0 !dbg !8 {
entry:
  %retval = alloca i32, align 4
  %i = alloca i32, align 4
  store i32 0, ptr %retval, align 4
    #dbg_declare(ptr %i, !13, !DIExpression(), !15)
  store i32 1, ptr %i, align 4, !dbg !15
  %0 = load i32, ptr %i, align 4, !dbg !16
  ret i32 %0, !dbg !16
}

attributes #0 = { mustprogress noinline norecurse nounwind optnone uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4, !5, !6, !100 ALIAS_FLAG}
!llvm.ident = !{!7}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "main.cpp", directory: "/tmp")
!2 = !{i32 2, !"CodeView", i32 1}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 8, !"PIC Level", i32 2}
!5 = !{i32 7, !"uwtable", i32 2}
!6 = !{i32 1, !"MaxTLSAlign", i32 65536}
!7 = !{!"clang"}
!8 = distinct !DISubprogram(name: "main", scope: !1, file: !1, line: 2, type: !9, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !12)
!9 = !DISubroutineType(types: !10)
!10 = !{!11}
!11 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!12 = !{}
!13 = !DILocalVariable(name: "i", scope: !8, file: !1, line: 3, type: !14)
!14 = !DIDerivedType(tag: DW_TAG_typedef, name: "Foo", file: !1, line: 1, baseType: !11)
!15 = !DILocation(line: 3, scope: !8)
!16 = !DILocation(line: 4, scope: !8)
!100 = !{i32 2, !"debugger-tuning", !"TUNE_PLACEHOLDER"}
ALIAS_PLACEHOLDER
